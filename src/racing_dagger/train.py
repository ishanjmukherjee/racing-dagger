"""One fixed recipe for fitting the learner to expert labels.

Behavior cloning and every DAgger round train with the same recipe, at every
label budget, so differences between the methods come from their data and not
from how each was tuned. The recipe:

* hold out ``val_fraction`` of the episodes, at least one, as a validation
  set. Whole episodes are held out because consecutive steps of a rollout
  are nearly identical; a split by label would leak near-copies of training
  examples into validation,
* initialize the network from ``seed``,
* minimize mean squared error between the network's output and the labels
  with AdamW at a constant learning rate, on minibatches drawn without
  replacement and reshuffled every epoch,
* every ``eval_every`` steps, measure validation error, and stop once it has
  not improved for ``patience`` evaluations or after ``max_steps`` steps,
* return the network from the evaluation with the lowest validation error.

Validation error clips the network's output to [-1, 1] as ``rollout`` does,
so it measures the same imitation error that ``rollout`` reports on the
learner's own states. On behavior-cloning data it is the error on states the
expert visits.

The step budget is in gradient steps, not epochs, so small datasets are not
trained for fewer steps than large ones; early stopping decides how long each
run needs.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from racing_dagger.car import CarConfig
from racing_dagger.policy import MLPPolicy, PolicyConfig
from racing_dagger.rollout import (
    Dataset,
    RacingEnv,
    StartConfig,
    collect,
    ray_balance_policy,
    rollout,
    sample_starts,
)


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 256
    max_steps: int = 100_000
    eval_every: int = 250
    patience: int = 20
    val_fraction: float = 0.1
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0 < self.val_fraction < 1:
            raise ValueError("val_fraction must be in (0, 1)")
        if min(self.batch_size, self.max_steps, self.eval_every, self.patience) < 1:
            raise ValueError("batch_size, max_steps, eval_every and patience must be positive")


@dataclass(frozen=True)
class TrainResult:
    """The trained network and how training went.

    ``train_mse`` and ``val_mse`` are the clipped errors of the returned
    network, the one from ``best_step``. ``steps`` is how many gradient steps
    ran before stopping. ``history`` has one entry per evaluation, with the
    mean training loss since the previous evaluation.
    """

    policy: MLPPolicy
    train_mse: float
    val_mse: float
    best_step: int
    steps: int
    seconds: float
    n_train: int
    n_val: int
    n_train_episodes: int
    n_val_episodes: int
    history: list[dict] = field(repr=False)

    def summary(self) -> dict:
        out = {k: v for k, v in asdict(self).items() if k not in ("policy", "history")}
        out["n_params"] = self.policy.n_params
        return out


def split_by_episode(data: Dataset, val_fraction: float, generator: torch.Generator) -> tuple[Dataset, Dataset]:
    """Training and validation sets with no episode in both."""
    episodes = data.episode.unique()
    n_val = max(1, round(val_fraction * len(episodes)))
    if n_val >= len(episodes):
        raise ValueError(f"need at least two episodes to hold one out, got {len(episodes)}")
    order = torch.randperm(len(episodes), generator=generator).to(episodes.device)
    is_val = torch.isin(data.episode, episodes[order[:n_val]])
    return data.select(~is_val), data.select(is_val)


@torch.no_grad()
def clipped_mse(policy: MLPPolicy, data: Dataset, chunk: int = 65_536) -> float:
    """Mean squared error of the policy's clipped output against the labels."""
    if len(data) == 0:
        return math.nan
    total = 0.0
    for i in range(0, len(data), chunk):
        pred = policy(data.obs[i : i + chunk]).clamp(-1.0, 1.0)
        total += (pred - data.label[i : i + chunk].to(pred.dtype)).square().sum().item()
    return total / len(data)


def train(
    data: Dataset,
    policy_config: PolicyConfig = PolicyConfig(),
    config: TrainConfig = TrainConfig(),
    device: torch.device | str | None = None,
) -> TrainResult:
    """Fit a fresh policy to ``data`` with the fixed recipe."""
    start = time.perf_counter()
    generator = torch.Generator().manual_seed(config.seed)
    train_set, val_set = split_by_episode(data, config.val_fraction, generator)
    train_set = train_set.to(device, torch.float32)
    val_set = val_set.to(device, torch.float32)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        policy = MLPPolicy(data.obs.shape[1], policy_config)
    policy = policy.to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    n = len(train_set)
    batch = min(config.batch_size, n)
    order = torch.randperm(n, generator=generator)
    cursor = 0

    def snapshot() -> dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in policy.state_dict().items()}

    best_val, best_step, best_state = clipped_mse(policy, val_set), 0, snapshot()
    history = [{"step": 0, "train_loss": math.nan, "val_mse": best_val}]
    running = torch.zeros((), device=device)
    since_eval = bad_evals = 0
    step = 0
    policy.train()
    for step in range(1, config.max_steps + 1):
        if cursor + batch > n:
            order = torch.randperm(n, generator=generator)
            cursor = 0
        idx = order[cursor : cursor + batch].to(train_set.obs.device)
        cursor += batch

        loss = (policy(train_set.obs[idx]) - train_set.label[idx]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running += loss.detach()
        since_eval += 1

        if step % config.eval_every == 0 or step == config.max_steps:
            policy.eval()
            val = clipped_mse(policy, val_set)
            policy.train()
            history.append({"step": step, "train_loss": (running / since_eval).item(), "val_mse": val})
            running.zero_()
            since_eval = 0
            if val < best_val:
                best_val, best_step, best_state = val, step, snapshot()
                bad_evals = 0
            else:
                bad_evals += 1
                if bad_evals >= config.patience:
                    break

    policy.load_state_dict(best_state)
    policy.eval()
    return TrainResult(
        policy=policy,
        train_mse=clipped_mse(policy, train_set),
        val_mse=best_val,
        best_step=best_step,
        steps=step,
        seconds=time.perf_counter() - start,
        n_train=len(train_set),
        n_val=len(val_set),
        n_train_episodes=train_set.n_episodes,
        n_val_episodes=val_set.n_episodes,
        history=history,
    )


def main(argv: list[str] | None = None) -> None:
    """Behavior-clone the expert from N labels, then drive the result on test tracks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--labels", type=int, default=100_000)
    parser.add_argument("--horizon", type=int, default=200, help="steps per data-collection rollout")
    parser.add_argument("--noise", type=float, default=0.3, help="steering noise std, for collection and evaluation")
    parser.add_argument("--start-lateral", type=float, default=0.0)
    parser.add_argument("--start-heading", type=float, default=0.0)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=TrainConfig.max_steps)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-cars", type=int, default=1000)
    parser.add_argument("--eval-laps", type=float, default=2.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("outputs/bc"))
    args = parser.parse_args(argv)

    car = CarConfig(steer_noise=args.noise)
    train_env = RacingEnv.from_split("data/tracks/train.npz", car=car)
    test_env = RacingEnv.from_split("data/tracks/test.npz", car=car)
    gen = torch.Generator().manual_seed(args.seed)

    t0 = time.perf_counter()
    expert = collect(
        train_env, args.labels, args.horizon,
        starts=StartConfig(args.start_lateral, args.start_heading), generator=gen,
    )
    collect_seconds = time.perf_counter() - t0
    policy_config = PolicyConfig(args.width, args.depth)
    result = train(expert.data, policy_config, TrainConfig(max_steps=args.max_steps, seed=args.seed), args.device)

    # The hand-written ray policy on the same validation states, as a reference point.
    _, val_set = split_by_episode(expert.data, TrainConfig.val_fraction, torch.Generator().manual_seed(args.seed))
    ray_val = clipped_mse(ray_balance_policy(train_env), val_set)

    track_id, s, lateral, heading = sample_starts(test_env, args.eval_cars, generator=gen)
    driven = rollout(
        test_env, result.policy, track_id, s, lateral, heading,
        max_steps=test_env.steps_for_laps(args.eval_laps, track_id), max_laps=args.eval_laps, generator=gen,
    )
    report = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "collection": {"env_steps": expert.env_steps, "n_rollouts": expert.n_rollouts, "seconds": collect_seconds},
        "train": result.summary(),
        "ray_balance_val_mse": ray_val,
        "eval": {
            "crash_free": 1 - driven.crashed.double().mean().item(),
            "mean_distance": driven.progress.mean().item(),
            "learner_state_mse": driven.learner_mse,
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    result.policy.save(args.out / "policy.pt")

    r, e = result, report["eval"]
    print(
        f"collected {args.labels} labels in {collect_seconds:.1f} s; "
        f"{r.n_train_episodes} train / {r.n_val_episodes} val episodes\n"
        f"trained {r.policy.n_params} params for {r.steps} steps in {r.seconds:.1f} s, best at step {r.best_step}\n"
        f"expert-state mse: train {r.train_mse:.5f}, val {r.val_mse:.5f} (ray-balance policy {ray_val:.5f})\n"
        f"test tracks, {args.eval_cars} cars x {args.eval_laps:g} laps: crash-free {e['crash_free']:.1%}, "
        f"mean distance {e['mean_distance']:.0f} m, learner-state mse {e['learner_state_mse']:.5f}"
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    steps = [h["step"] for h in r.history[1:]]
    ax.plot(steps, [h["train_loss"] for h in r.history[1:]], label="train loss (unclipped, running mean)")
    ax.plot([h["step"] for h in r.history], [h["val_mse"] for h in r.history], label="validation mse (clipped)")
    ax.axvline(r.best_step, color="0.5", ls=":", label=f"best, step {r.best_step}")
    ax.axhline(ray_val, color="C3", ls="--", lw=1, label="ray-balance policy on validation")
    ax.set_yscale("log")
    ax.set_xlabel("gradient step")
    ax.set_ylabel("squared error")
    ax.set_title(
        f"BC on {args.labels} labels, noise {args.noise:g}, width {args.width} depth {args.depth}", fontsize=10
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "curve.png", dpi=130)
    plt.close(fig)
    print(f"wrote {args.out}/report.json, policy.pt and curve.png")


if __name__ == "__main__":
    main()
