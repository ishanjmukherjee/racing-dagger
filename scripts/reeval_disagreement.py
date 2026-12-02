"""Re-evaluate saved policies, recording disagreement with the expert at every step.

For each run directory in a plan file (one per line), loads its ``policy.pt``
and the track split named in its ``report.json``, drives 500 cars for one lap
from the same fixed starts for every run (noise-free, as in evaluation), and
writes ``disagreement.npz`` beside the run (``--laps`` and ``--name`` drive
more laps and pick another file name). The file holds the per-car arrays
of ``evaluate.evaluate`` plus ``step_sq_error_sum`` and ``step_active``, the
squared disagreement summed over the cars still driving at each step and
their number. Runs that already have the file are skipped.

Training is not repeated. Evaluation starts differ from the ones in each
run's ``report.json``, which depended on how much randomness its training
used; here every policy faces identical drives.

Usage, inside a Slurm array task or alone:
  python scripts/reeval_disagreement.py PLAN [--task K --ntasks N] [--jobs J]
      [--laps 1] [--name disagreement.npz]
Task K of N takes lines K, K + N, ... and runs J at a time, one per core.
"""

import argparse
import json
import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path

N_CARS, SEED = 500, 20261201
_envs = {}


def run(run_dir: str, laps: float, name: str) -> str:
    import numpy as np
    import torch

    from racing_dagger.car import CarConfig
    from racing_dagger.evaluate import evaluate
    from racing_dagger.policy import MLPPolicy
    from racing_dagger.rollout import ObsConfig, RacingEnv

    torch.set_num_threads(1)
    d = Path(run_dir)
    out = d / name
    if out.exists():
        return f"skip {d}"
    args = json.loads((d / "report.json").read_text())["args"]
    tracks = Path(args["tracks_dir"]) / "test.npz"
    obs = ObsConfig(steer=not args.get("no_steer_obs", False))
    key = (tracks, obs)
    if key not in _envs:
        _envs[key] = RacingEnv.from_split(tracks, car=CarConfig(steer_noise=0.0), obs=obs)
    policy = MLPPolicy.load(d / "policy.pt")
    summary, per_car = evaluate(_envs[key], policy, N_CARS, laps, torch.Generator().manual_seed(SEED))
    tmp = d / name.replace(".npz", ".tmp.npz")
    np.savez_compressed(tmp, **per_car, crash_free=summary["crash_free"])
    os.replace(tmp, out)
    return f"done {d} crash-free {summary['crash_free']:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--ntasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    parser.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    parser.add_argument("--laps", type=float, default=1.0)
    parser.add_argument("--name", default="disagreement.npz")
    args = parser.parse_args()
    runs = [line.strip() for line in args.plan.read_text().splitlines() if line.strip()]
    mine = runs[args.task :: args.ntasks]
    print(f"task {args.task} of {args.ntasks}: {len(mine)} runs, {args.jobs} at a time", flush=True)
    with Pool(args.jobs) as pool:
        for line in pool.imap_unordered(partial(run, laps=args.laps, name=args.name), mine):
            print(line, flush=True)


if __name__ == "__main__":
    main()
