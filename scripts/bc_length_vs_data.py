"""Does BC get worse at 2 m because of more data, or because larger budgets train longer?

Train BC on the sweep's exact data (3k or 100k labels, seeds 0-2) for fixed
lengths of 10k, 30k and 100k steps (each with its own full cosine schedule and
no early stopping), and evaluate every model from the same 500 starts.
Uses every training track and chooses checkpoints by validation error, as the
first sweeps did.

Usage, from the repository root:
  uv run python scripts/bc_length_vs_data.py OUT.json
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import torch



def run(job):
    torch.set_num_threads(1)
    from racing_dagger.evaluate import evaluate
    from racing_dagger.policy import PolicyConfig
    from racing_dagger.rollout import RacingEnv, collect
    from racing_dagger.train import TrainConfig, train

    labels, seed, steps = job
    tracks = Path("data/tracks_w2")
    train_env = RacingEnv.from_split(tracks / "train.npz")
    test_env = RacingEnv.from_split(tracks / "test.npz")
    data = collect(train_env, labels, 50, generator=torch.Generator().manual_seed(seed)).data
    result = train(data, PolicyConfig(), TrainConfig(max_steps=steps, min_steps=steps, seed=seed))
    summary, _ = evaluate(test_env, result.policy, 500, 1.0, torch.Generator().manual_seed(123))
    return {
        "labels": labels, "seed": seed, "steps": steps, "best_step": result.best_step,
        "train_mse": result.train_mse, "val_mse": result.val_mse,
        "crash_free": summary["crash_free"], "learner_mse": summary["learner_state_mse"],
        "distance_median": summary["distance_median"],
    }


if __name__ == "__main__":
    jobs = [(n, s, L) for L in (100_000, 30_000, 10_000) for n in (3000, 100_000) for s in (0, 1, 2)]
    with Pool(6) as pool:
        out = pool.map(run, jobs)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=2))
    for L in (10_000, 30_000, 100_000):
        for n in (3000, 100_000):
            rows = [r for r in out if r["labels"] == n and r["steps"] == L]
            cf = " ".join(f"{100 * r['crash_free']:3.0f}" for r in rows)
            lm = sum(r["learner_mse"] for r in rows) / len(rows)
            vm = sum(r["val_mse"] for r in rows) / len(rows)
            print(f"{L // 1000:3d}k steps, {n // 1000:3d}k labels: crash-free {cf} | learner-state {lm:.4f} | val {vm:.6f}")
