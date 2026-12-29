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
* return the copy with the lowest validation error, or, when a driving
  selector is given, the checkpoint that drives best (see below).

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

Choosing a checkpoint by driving. Validation error measures imitation on the
states in the data, which for behavior cloning are only the expert's states.
At 2 m wide, long training on large budgets kept lowering it while the
policy's error on its own states and its crash rate rose sharply, so the
lowest-validation checkpoint can be one that drives worst. With
``selector``, a callable scoring a policy by how far it drives (see
``evaluate.DrivingSelector``), training scores the network every
``select_every`` steps (at the first evaluation past each multiple), at the last step, and at the lowest-validation
checkpoint, and returns the highest-scoring one, breaking ties by lower
validation error. Stopping is unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from racing_dagger.car import CarConfig
from racing_dagger.evaluate import DrivingSelector, evaluate
from racing_dagger.policy import MLPPolicy, PolicyConfig
from racing_dagger.rollout import Dataset, ObsConfig, RacingEnv, StartConfig, collect, ray_balance_policy


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 256
    max_steps: int = 100_000
    min_steps: int = 20_000
    eval_every: int = 250
    patience: int = 40
    select_every: int = 10_000
    val_fraction: float = 0.1
    seed: int = 0
    # Standard deviation of Gaussian noise added to every training observation,
    # drawn afresh for each minibatch; labels are left as they are.
    obs_jitter: float = 0.0
    # The same, added only to observation column ``steer_col`` (the wheel angle).
    steer_jitter: float = 0.0
    steer_col: int | None = None

    def __post_init__(self) -> None:
        if not 0 < self.val_fraction < 1:
            raise ValueError("val_fraction must be in (0, 1)")
        if min(self.batch_size, self.max_steps, self.eval_every, self.patience, self.select_every) < 1:
            raise ValueError("batch_size, max_steps, eval_every, patience and select_every must be positive")
        if not 0 <= self.min_steps <= self.max_steps:
            raise ValueError("min_steps must be in [0, max_steps]")
        if self.obs_jitter < 0 or self.steer_jitter < 0:
            raise ValueError("obs_jitter and steer_jitter must be non-negative")
        if self.steer_jitter > 0 and self.steer_col is None:
            raise ValueError("steer_jitter needs steer_col")


@dataclass(frozen=True)
class TrainResult:
    """The trained network and how training went.

    ``train_mse`` and ``val_mse`` are the clipped errors of the returned
    network, the one from ``best_step``. ``steps`` is how many gradient
    steps ran before stopping. ``selection`` is ``"validation"`` or
    ``"driving"``; with driving, ``drive_score`` is the returned network's
    score and ``val_best_step`` the lowest-validation checkpoint, which may
    differ from ``best_step``. ``history`` has one entry per evaluation, with
    the mean training loss since the previous evaluation, the learning rate,
    and the driving score where one was taken.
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
    selection: str = "validation"
    drive_score: float = math.nan
    val_best_step: int = 0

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
    selector: Callable[[MLPPolicy], float] | None = None,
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

    # Driving selection: the best (score, -val) checkpoint seen, and steps already scored.
    chosen: tuple[float, float, int, dict[str, torch.Tensor]] | None = None
    scored: set[int] = set()
    next_select = config.select_every

    def consider(at: int, val: float, state: dict[str, torch.Tensor] | None = None) -> None:
        nonlocal chosen
        if at in scored:
            return
        scored.add(at)
        if state is not None:
            current = snapshot()
            policy.load_state_dict(state)
        policy.eval()
        score = selector(policy)
        candidate = (score, -val, at, snapshot())
        if state is not None:
            policy.load_state_dict(current)
        policy.train()
        # Every scored step is an evaluation step, so it already has a history entry.
        next(h for h in reversed(history) if h["step"] == at)["drive_score"] = score
        if chosen is None or candidate[:2] > chosen[:2]:
            chosen = candidate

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

        obs = train_set.obs[idx]
        if config.obs_jitter > 0:
            obs = obs + config.obs_jitter * torch.randn(obs.shape, generator=generator).to(obs.device)
        if config.steer_jitter > 0:
            obs = obs.clone()
            obs[:, config.steer_col] += config.steer_jitter * torch.randn(len(obs), generator=generator).to(obs.device)
        loss = (policy(obs) - train_set.label[idx]).square().mean()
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
            if selector is not None and step >= next_select:
                consider(step, val)
                next_select += config.select_every
            if val < best_val:
                best_val, best_step, best_state = val, step, snapshot()
                bad_evals = 0
            else:
                bad_evals += 1
                if bad_evals >= config.patience and step >= config.min_steps:
                    break

    selection, drive_score, val_best_step = "validation", math.nan, best_step
    if selector is not None:
        last_val = next(h["val_mse"] for h in reversed(history) if h["step"] == step and "val_mse" in h)
        consider(step, last_val)
        consider(best_step, best_val, best_state)
        drive_score, neg_val, best_step, best_state = chosen
        best_val, selection = -neg_val, "driving"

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
        selection=selection,
        drive_score=drive_score,
        val_best_step=val_best_step,
    )


def make_envs(
    tracks_dir: Path, collect_noise: float, eval_noise: float = 0.0, obs: ObsConfig = ObsConfig()
) -> tuple[RacingEnv, RacingEnv, RacingEnv]:
    """Environments for collecting data, choosing checkpoints, and evaluating.

    Collection drives the training tracks with ``collect_noise``. Choosing
    checkpoints by driving stands in for evaluation, so it drives the same
    training tracks with ``eval_noise``, as evaluation does on the test
    tracks. When the two noise levels match, one training environment serves
    both. ``obs`` sets the learner's observation in all three.
    """
    train = RacingEnv.from_split(tracks_dir / "train.npz", car=CarConfig(steer_noise=collect_noise), obs=obs)
    select = train if collect_noise == eval_noise else RacingEnv.from_split(
        tracks_dir / "train.npz", car=CarConfig(steer_noise=eval_noise), obs=obs
    )
    test = RacingEnv.from_split(tracks_dir / "test.npz", car=CarConfig(steer_noise=eval_noise), obs=obs)
    return train, select, test


def selection_split(
    env: RacingEnv, n_select: int, seed: int, select_env: RacingEnv | None = None
) -> tuple[torch.Tensor | None, DrivingSelector | None]:
    """Hold out the last ``n_select`` training tracks for choosing checkpoints by driving.

    Returns the tracks data collection may use and a selector scoring
    policies on the held-out ones, driving in ``select_env`` (same tracks,
    possibly different noise) if given, else in ``env``. With
    ``n_select = 0``, every track is usable and checkpoints are chosen by
    validation error.
    """
    if n_select <= 0:
        return None, None
    k = env.tracks.n_tracks
    if n_select >= k:
        raise ValueError(f"cannot hold out {n_select} of {k} training tracks")
    held_out = torch.arange(k - n_select, k, device=env.device)
    return torch.arange(k - n_select, device=env.device), DrivingSelector(select_env or env, held_out, seed=seed)


def save_history(history: list[dict], path: Path) -> None:
    """One array per column of the training history, NaN where an evaluation lacks the column."""
    columns = dict.fromkeys(k for h in history for k in h)
    np.savez_compressed(path, **{k: np.array([h.get(k, math.nan) for h in history]) for k in columns})


def plot_curve(history: list[dict], best_step: int, ray_val: float, title: str, path: Path) -> None:
    """Training loss and validation error against gradient step, with the kept checkpoint and the ray policy."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from racing_dagger import plotstyle

    plotstyle.setup()
    fig, ax = plt.subplots(figsize=(plotstyle.WIDTH, 5.6), facecolor=plotstyle.SURFACE, layout="constrained")
    ax.plot([h["step"] for h in history[1:]], [h["train_loss"] for h in history[1:]],
            label="train loss (unclipped, running mean)")
    ax.plot([h["step"] for h in history], [h["val_mse"] for h in history], label="validation mse (clipped)")
    ax.axvline(best_step, color="0.5", ls=":", label=f"best, step {best_step}")
    ax.axhline(ray_val, color="C3", ls="--", lw=1, label="ray-balance policy on validation")
    ax.set_yscale("log")
    ax.set_xlabel("gradient step")
    ax.set_ylabel("squared error")
    ax.set_title(title)
    ax.legend()
    plotstyle.save(fig, path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Behavior-clone the expert from N labels, then drive the result on test tracks."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--tracks-dir", type=Path, default=Path("data/tracks"), help="holds train.npz and test.npz")
    parser.add_argument("--labels", type=int, default=100_000)
    parser.add_argument("--horizon", type=int, default=50, help="steps per data-collection rollout")
    parser.add_argument("--noise", type=float, default=0.0, help="steering noise std while collecting data")
    parser.add_argument(
        "--eval-noise", type=float, default=0.0,
        help="steering noise std for evaluation and for choosing checkpoints by driving",
    )
    parser.add_argument("--start-lateral", type=float, default=0.0)
    parser.add_argument("--start-heading", type=float, default=0.0)
    parser.add_argument(
        "--no-steer-obs", action="store_true", help="leave the current wheel angle out of the learner's observation"
    )
    parser.add_argument(
        "--obs-jitter", type=float, default=0.0,
        help="std of Gaussian noise added to training observations (labels unchanged)",
    )
    parser.add_argument(
        "--steer-jitter", type=float, default=0.0,
        help="std of Gaussian noise added only to the wheel-angle feature of training observations",
    )
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=TrainConfig.max_steps)
    parser.add_argument(
        "--select-tracks", type=int, default=100,
        help="hold out this many training tracks to choose checkpoints by driving; 0 chooses by validation error",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-cars", type=int, default=500)
    parser.add_argument("--eval-laps", type=float, default=1.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--curve", action="store_true", help="also draw curve.png from the training history")
    parser.add_argument("--out", type=Path, default=Path("outputs/bc"))
    args = parser.parse_args(argv)

    train_env, select_env, test_env = make_envs(
        args.tracks_dir, args.noise, args.eval_noise, ObsConfig(steer=not args.no_steer_obs)
    )
    gen = torch.Generator().manual_seed(args.seed)
    track_ids, selector = selection_split(train_env, args.select_tracks, args.seed, select_env)

    t0 = time.perf_counter()
    expert = collect(
        train_env, args.labels, args.horizon,
        starts=StartConfig(args.start_lateral, args.start_heading), generator=gen, track_ids=track_ids,
    )
    collect_seconds = time.perf_counter() - t0
    if args.steer_jitter > 0 and args.no_steer_obs:
        parser.error("--steer-jitter needs the wheel angle in the observation")
    train_config = TrainConfig(
        max_steps=args.max_steps, seed=args.seed, obs_jitter=args.obs_jitter,
        steer_jitter=args.steer_jitter, steer_col=train_env.sensor.config.n_rays if args.steer_jitter > 0 else None,
    )
    result = train(expert.data, PolicyConfig(args.width, args.depth), train_config, args.device, selector)

    # The hand-written ray policy on the same validation states, as a reference point.
    _, val_set = split_by_episode(expert.data, train_config.val_fraction, torch.Generator().manual_seed(args.seed))
    ray_val = clipped_mse(ray_balance_policy(train_env), val_set)

    eval_summary, per_car = evaluate(test_env, result.policy, args.eval_cars, args.eval_laps, gen)
    report = {
        "method": "bc",
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "collection": {
            "env_steps": expert.env_steps,
            "n_rollouts": expert.n_rollouts,
            "n_crashed": expert.n_crashed,
            "seconds": collect_seconds,
        },
        "train": result.summary(),
        "ray_balance_val_mse": ray_val,
        "eval": eval_summary,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.out / "eval_cars.npz", **per_car)
    result.policy.save(args.out / "policy.pt")
    save_history(result.history, args.out / "history.npz")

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

    if args.curve:
        plot_curve(r.history, r.best_step, ray_val,
                   f"BC on {args.labels} labels, noise {args.noise:g}, width {args.width} depth {args.depth}",
                   args.out / "curve.png")
    print(f"wrote {args.out}/report.json, eval_cars.npz, policy.pt, history.npz{', curve.png' * args.curve}")


if __name__ == "__main__":
    main()
