"""DAgger: aggregate expert labels on the states the learner itself reaches.

With a budget of ``n_labels`` expert labels and ``rounds`` rounds, each round
collects an equal share of the labels:

* round 0: the expert drives, exactly as behavior cloning collects data,
* every later round: the policy trained in the previous round drives
  (``beta = 0``), and the expert labels every state it reaches before it
  crashes or the rollout ends.

Small budgets get fewer rounds. Round 0 trains on its data alone, so it
needs at least two rollouts, one to hold out for validation
(``--min-first-round-labels``, default two rollouts). Every later round adds
to data that already holds those, so it needs only one full rollout
(``--min-round-labels``, default one rollout); a smaller share would cut its
rollouts short. The command line uses the most rounds, up to ``--rounds``,
that fit, splitting the budget evenly when every round gets at least the
first-round minimum and otherwise giving round 0 exactly that minimum and
splitting the rest evenly. With 200-step rollouts that is 4 rounds at 1k
labels (400, then 3 x 200), 9 at 2k and 10 from 3k up. Reports record
``rounds_used`` and ``round_sizes``.

After each round, a fresh network is trained from scratch on all labels so
far with the same recipe behavior cloning uses (``train.train``). The policy
returned is the one from the last round, trained on all ``n_labels`` labels.

Everything a run spends matches behavior cloning except how its data is
gathered: the same label budget, the same rollout length and random starts,
the same training recipe and the same evaluation. So differences between the
methods come from which states get labeled. DAgger also spends environment
steps on learner rollouts and trains ``rounds`` networks, which the report
records.

Validation is held out from the aggregated data by whole rollouts, so it
mixes expert and learner states and is not comparable to behavior cloning's
validation error. Driving metrics and the learner's error on its own states
compare the two methods.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from racing_dagger.evaluate import DrivingSelector, evaluate
from racing_dagger.policy import MLPPolicy, PolicyConfig
from racing_dagger.rollout import Collection, Dataset, ObsConfig, RacingEnv, StartConfig, collect
from racing_dagger.train import TrainConfig, TrainResult, make_envs, selection_split, train


def round_sizes(n_labels: int, max_rounds: int, first_min: int, later_min: int) -> list[int]:
    """Labels per round: as many rounds as fit, up to ``max_rounds``.

    Round 0 needs at least ``first_min`` labels and every later round at
    least ``later_min``. When an even split gives every round ``first_min``,
    the budget is split evenly; otherwise round 0 gets exactly ``first_min``
    and the rest is split evenly. A budget below ``first_min`` is one round,
    which is behavior cloning.
    """
    if min(max_rounds, first_min, later_min) < 1:
        raise ValueError("max_rounds, first_min and later_min must be positive")
    if n_labels < first_min:
        return [n_labels]
    rounds = min(max_rounds, 1 + (n_labels - first_min) // later_min)
    if rounds == 1 or n_labels // rounds >= first_min:
        return split_evenly(n_labels, rounds)
    return [first_min] + split_evenly(n_labels - first_min, rounds - 1)


def split_evenly(total: int, parts: int) -> list[int]:
    """``parts`` sizes that sum to ``total`` and differ by at most one, larger ones first."""
    if parts < 1 or total < parts:
        raise ValueError(f"cannot split {total} labels into {parts} non-empty rounds")
    base, extra = divmod(total, parts)
    return [base + 1] * extra + [base] * (parts - extra)


@dataclass(frozen=True)
class DaggerResult:
    """The final policy, all labels it was trained on, and one record per round."""

    policy: MLPPolicy
    data: Dataset
    rounds: list[dict]
    final_train: TrainResult
    env_steps: int
    n_rollouts: int
    collect_seconds: float
    train_seconds: float


def _round_record(i: int, part: Collection, result: TrainResult, collect_seconds: float) -> dict:
    return {
        "round": i,
        "driver": "expert" if i == 0 else "learner",
        "n_labels": len(part.data),
        "env_steps": part.env_steps,
        "n_rollouts": part.n_rollouts,
        "n_crashed": part.n_crashed,
        "learner_state_mse": part.learner_mse,
        "collect_seconds": collect_seconds,
        "train": result.summary(),
    }


def dagger(
    env: RacingEnv,
    n_labels: int,
    rounds: int = 10,
    horizon: int = 50,
    policy_config: PolicyConfig = PolicyConfig(),
    train_config: TrainConfig = TrainConfig(),
    starts: StartConfig = StartConfig(),
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
    track_ids: torch.Tensor | None = None,
    selector: Callable[[MLPPolicy], float] | None = None,
    sizes: list[int] | None = None,
) -> DaggerResult:
    """Run DAgger with ``n_labels`` expert labels split evenly over ``rounds`` rounds.

    Rollouts start on ``track_ids`` if given. ``selector``, if given, is passed
    to every round's training to choose its checkpoint by driving. ``sizes``,
    if given, are the labels per round and override the even split.
    """
    parts: list[Dataset] = []
    records: list[dict] = []
    policy: MLPPolicy | None = None
    result: TrainResult | None = None
    env_steps = n_rollouts = 0
    collect_seconds = train_seconds = 0.0
    if sizes is None:
        sizes = split_evenly(n_labels, rounds)
    elif sum(sizes) != n_labels:
        raise ValueError(f"round sizes {sizes} do not sum to {n_labels}")
    for i, n in enumerate(sizes):
        start = time.perf_counter()
        part = collect(
            env, n, horizon,
            policy=policy, beta=None if policy is None else 0.0,
            starts=starts, generator=generator, track_ids=track_ids,
        )
        seconds = time.perf_counter() - start
        parts.append(part.data)
        result = train(Dataset.concat(parts), policy_config, train_config, device, selector)
        policy = result.policy
        records.append(_round_record(i, part, result, seconds))
        env_steps += part.env_steps
        n_rollouts += part.n_rollouts
        collect_seconds += seconds
        train_seconds += result.seconds
    return DaggerResult(
        policy=policy,
        data=Dataset.concat(parts),
        rounds=records,
        final_train=result,
        env_steps=env_steps,
        n_rollouts=n_rollouts,
        collect_seconds=collect_seconds,
        train_seconds=train_seconds,
    )


def main(argv: list[str] | None = None) -> None:
    """Run DAgger with N labels, then drive the final policy on test tracks."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--tracks-dir", type=Path, default=Path("data/tracks"), help="holds train.npz and test.npz")
    parser.add_argument("--labels", type=int, default=10_000)
    parser.add_argument("--rounds", type=int, default=10, help="rounds when the budget allows")
    parser.add_argument(
        "--min-first-round-labels", type=int, default=None,
        help="labels round 0 needs, enough to hold out a validation rollout (default: two rollouts)",
    )
    parser.add_argument(
        "--min-round-labels", type=int, default=None,
        help="labels every later round needs (default: one rollout)",
    )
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
    parser.add_argument("--out", type=Path, default=Path("outputs/dagger"))
    args = parser.parse_args(argv)

    train_env, select_env, test_env = make_envs(
        args.tracks_dir, args.noise, args.eval_noise, ObsConfig(steer=not args.no_steer_obs)
    )
    gen = torch.Generator().manual_seed(args.seed)
    track_ids, selector = selection_split(train_env, args.select_tracks, args.seed, select_env)

    sizes = round_sizes(
        args.labels, args.rounds,
        args.min_first_round_labels or 2 * args.horizon, args.min_round_labels or args.horizon,
    )
    run = dagger(
        train_env, args.labels, len(sizes), args.horizon,
        PolicyConfig(args.width, args.depth), TrainConfig(max_steps=args.max_steps, seed=args.seed),
        starts=StartConfig(args.start_lateral, args.start_heading),
        generator=gen, device=args.device, track_ids=track_ids, selector=selector, sizes=sizes,
    )
    eval_summary, per_car = evaluate(test_env, run.policy, args.eval_cars, args.eval_laps, gen)
    report = {
        "method": "dagger",
        "rounds_used": len(sizes),
        "round_sizes": sizes,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "collection": {
            "env_steps": run.env_steps,
            "n_rollouts": run.n_rollouts,
            "n_crashed": sum(r["n_crashed"] for r in run.rounds),
            "seconds": run.collect_seconds,
        },
        "train": run.final_train.summary() | {"total_seconds_all_rounds": run.train_seconds},
        "rounds": run.rounds,
        "eval": eval_summary,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.out / "eval_cars.npz", **per_car)
    run.policy.save(args.out / "policy.pt")

    for r in run.rounds:
        mse = "" if math.isnan(r["learner_state_mse"]) else f"  learner-state mse while collecting {r['learner_state_mse']:.5f}"
        print(
            f"round {r['round']:2d} ({r['driver']:7s}): {r['n_labels']} labels from {r['n_rollouts']} rollouts, "
            f"{r['n_crashed']} crashed{mse}; trained {r['train']['steps']} steps, val {r['train']['val_mse']:.6f}"
        )
    e = eval_summary
    print(
        f"test tracks, {args.eval_cars} cars x {args.eval_laps:g} laps: crash-free {e['crash_free']:.1%} "
        f"+- {e['crash_free_se']:.1%}, distance mean {e['distance_mean']:.0f} m, "
        f"learner-state mse {e['learner_state_mse']:.6f}\n"
        f"collected for {run.collect_seconds:.1f} s, trained for {run.train_seconds:.1f} s; wrote {args.out}"
    )


if __name__ == "__main__":
    main()
