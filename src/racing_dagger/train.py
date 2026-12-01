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
  with AdamW for at most ``max_steps`` gradient steps, on minibatches drawn
  without replacement and reshuffled every epoch. The learning rate starts
  at ``lr`` and follows a cosine down to zero at ``max_steps``, so late
  checkpoints are settled rather than noisy,
* every ``eval_every`` steps, measure validation error, and keep a copy of
  the network whenever it is the lowest so far,
* stop once validation error has not improved for ``patience`` evaluations,
  but never before ``min_steps``,
* return the copy with the lowest validation error.

The stopping rule was chosen from full-length runs at 3k and 10k labels on
tracks 4, 3 and 2 m wide. Validation error keeps improving slowly as the
learning rate decays, with the best checkpoint anywhere from step 16k to
95k. A patience of 5k steps stopped too soon (median 1.3x, worst 2.5x the
full run's best validation error). The default 10k steps matched the full
run's best in the median run, was at worst 1.5x off, and stopped at about
62k steps on average.

Validation error clips the network's output to [-1, 1] as ``rollout`` does,
so it measures the same imitation error that ``rollout`` reports on the
learner's own states. On behavior-cloning data it is the error on states the
expert visits.

The budget is in gradient steps, not epochs, so small datasets are not
trained for fewer steps than large ones.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from racing_dagger.car import CarConfig
from racing_dagger.evaluate import evaluate
from racing_dagger.policy import MLPPolicy, PolicyConfig
from racing_dagger.rollout import Dataset, RacingEnv, StartConfig, collect, ray_balance_policy


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 256
    max_steps: int = 100_000
    min_steps: int = 20_000
    eval_every: int = 250
    patience: int = 40
    val_fraction: float = 0.1
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0 < self.val_fraction < 1:
            raise ValueError("val_fraction must be in (0, 1)")
        if min(self.batch_size, self.max_steps, self.eval_every, self.patience) < 1:
            raise ValueError("batch_size, max_steps, eval_every and patience must be positive")
        if not 0 <= self.min_steps <= self.max_steps:
            raise ValueError("min_steps must be in [0, max_steps]")


@dataclass(frozen=True)
class TrainResult:
    """The trained network and how training went.

    ``train_mse`` and ``val_mse`` are the clipped errors of the returned
    network, the one from ``best_step``. ``steps`` is how many gradient
    steps ran before stopping. ``history`` has one entry per
    evaluation, with the mean training loss since the previous evaluation
    and the learning rate at that step.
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
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.max_steps, eta_min=0.0)

    n = len(train_set)
    batch = min(config.batch_size, n)
    order = torch.randperm(n, generator=generator)
    cursor = 0

    def snapshot() -> dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in policy.state_dict().items()}

    best_val, best_step, best_state = clipped_mse(policy, val_set), 0, snapshot()
    history = [{"step": 0, "train_loss": math.nan, "val_mse": best_val, "lr": config.lr}]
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
        schedule.step()
        running += loss.detach()
        since_eval += 1

        if step % config.eval_every == 0 or step == config.max_steps:
            policy.eval()
            val = clipped_mse(policy, val_set)
            policy.train()
            history.append(
                {
                    "step": step,
                    "train_loss": (running / since_eval).item(),
                    "val_mse": val,
                    "lr": optimizer.param_groups[0]["lr"],
                }
            )
            running.zero_()
            since_eval = 0
            if val < best_val:
                best_val, best_step, best_state = val, step, snapshot()
                bad_evals = 0
            else:
                bad_evals += 1
                if bad_evals >= config.patience and step >= config.min_steps:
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
    parser.add_argument("--tracks-dir", type=Path, default=Path("data/tracks"), help="holds train.npz and test.npz")
    parser.add_argument("--labels", type=int, default=100_000)
    parser.add_argument("--horizon", type=int, default=50, help="steps per data-collection rollout")
    parser.add_argument("--noise", type=float, default=0.0, help="steering noise std, for collection and evaluation")
    parser.add_argument("--start-lateral", type=float, default=0.0)
    parser.add_argument("--start-heading", type=float, default=0.0)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=TrainConfig.max_steps)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-cars", type=int, default=500)
    parser.add_argument("--eval-laps", type=float, default=1.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("outputs/bc"))
    args = parser.parse_args(argv)

    car = CarConfig(steer_noise=args.noise)
    train_env = RacingEnv.from_split(args.tracks_dir / "train.npz", car=car)
    test_env = RacingEnv.from_split(args.tracks_dir / "test.npz", car=car)
    gen = torch.Generator().manual_seed(args.seed)

    t0 = time.perf_counter()
    expert = collect(
        train_env, args.labels, args.horizon,
        starts=StartConfig(args.start_lateral, args.start_heading), generator=gen,
    )
    collect_seconds = time.perf_counter() - t0
    train_config = TrainConfig(max_steps=args.max_steps, seed=args.seed)
    result = train(expert.data, PolicyConfig(args.width, args.depth), train_config, args.device)

    # The hand-written ray policy on the same validation states, as a reference point.
    _, val_set = split_by_episode(expert.data, train_config.val_fraction, torch.Generator().manual_seed(args.seed))
    ray_val = clipped_mse(ray_balance_policy(train_env), val_set)

    eval_summary, per_car = evaluate(test_env, result.policy, args.eval_cars, args.eval_laps, gen)
    report = {
        "method": "bc",
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "collection": {"env_steps": expert.env_steps, "n_rollouts": expert.n_rollouts, "seconds": collect_seconds},
        "train": result.summary(),
        "ray_balance_val_mse": ray_val,
        "eval": eval_summary,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.out / "eval_cars.npz", **per_car)
    result.policy.save(args.out / "policy.pt")

    r, e = result, eval_summary
    print(
        f"collected {args.labels} labels in {collect_seconds:.1f} s; "
        f"{r.n_train_episodes} train / {r.n_val_episodes} val rollouts\n"
        f"trained {r.policy.n_params} params for {r.steps} steps in {r.seconds:.1f} s, best at step {r.best_step}\n"
        f"expert-state mse: train {r.train_mse:.6f}, val {r.val_mse:.6f} (ray-balance policy {ray_val:.5f})\n"
        f"test tracks, {args.eval_cars} cars x {args.eval_laps:g} laps: crash-free {e['crash_free']:.1%} "
        f"+- {e['crash_free_se']:.1%}, distance mean {e['distance_mean']:.0f} m median {e['distance_median']:.0f} m, "
        f"learner-state mse {e['learner_state_mse']:.6f}"
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([h["step"] for h in r.history[1:]], [h["train_loss"] for h in r.history[1:]],
            label="train loss (unclipped, running mean)")
    ax.plot([h["step"] for h in r.history], [h["val_mse"] for h in r.history], label="validation mse (clipped)")
    ax.axvline(r.best_step, color="0.5", ls=":", label=f"best, step {r.best_step}")
    ax.axhline(ray_val, color="C3", ls="--", lw=1, label="ray-balance policy on validation")
    ax.set_yscale("log")
    ax.set_xlabel("gradient step")
    ax.set_ylabel("squared error")
    ax.set_title(f"BC on {args.labels} labels, noise {args.noise:g}, width {args.width} depth {args.depth}", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "curve.png", dpi=130)
    plt.close(fig)
    print(f"wrote {args.out}/report.json, eval_cars.npz, policy.pt and curve.png")


if __name__ == "__main__":
    main()
