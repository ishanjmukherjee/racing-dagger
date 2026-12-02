"""What small collection noise changes in the expert's data.

Behavior cloning goes from far behind DAgger to level with it between
collection noise 0 and about 0.005, while the expert's sideways reach from
the centerline does not change. This measures two things noise could
change instead, per track width and noise level, from expert rollouts of
200 steps (the collection horizon) on the training tracks:

* copying the wheel angle: the learner sees the current wheel angle
  divided by max_steer, which without noise is the expert's previous
  command. ``copy_mse`` is the mean squared difference between that
  feature and the expert's label, the error of a policy that only copies
  it. It is compared with behavior cloning's held-out error epsilon at
  10k labels from the sweep reports, when they exist.
* distance from the expert's own path: each noisy rollout is paired with
  a noise-free one from the same start, and ``path_dev`` is the distance
  between the two cars at the same step, over steps 20-200 (median and
  95th percentile), in meters and as a fraction of the half-width.

Usage:
  uv run python scripts/expert_noise_footprint.py OUT_PREFIX [--noises 0 0.0005 ...] [--widths 3 2.5 ...]
writes OUT_PREFIX.csv and OUT_PREFIX.png.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from racing_dagger.car import CarConfig
from racing_dagger.rollout import RacingEnv, _where, sample_starts

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out_prefix", type=Path)
parser.add_argument("--noises", type=float, nargs="+", default=[0, 0.0005, 0.002, 0.005, 0.01, 0.025, 0.2])
parser.add_argument("--widths", type=float, nargs="+", default=[8, 3, 2.75, 2.5, 2.25, 2])
parser.add_argument("--cars", type=int, default=1000)
parser.add_argument("--horizon", type=int, default=200)
args = parser.parse_args()
torch.set_grad_enabled(False)


def tracks_dir(w):
    return Path("data/tracks" if w == 8 else f"data/tracks_w{w:g}")


def drive(env, starts, seed):
    """Expert rollouts from ``starts``: positions (T, B, 2), copy errors and on-track masks (T, B)."""
    g = torch.Generator().manual_seed(seed)
    state = env.reset(*starts, generator=g)
    active = torch.ones(len(starts[0]), dtype=torch.bool)
    pos, copy_err, mask = [], [], []
    for _ in range(args.horizon):
        label = env.expert_action(state)
        wheel = state.car.steer / env.car_config.max_steer
        pos.append(state.car.pos.clone())
        copy_err.append((label.clamp(-1, 1) - wheel) ** 2)
        mask.append(active.clone())
        state = _where(active, env.step(state, label, g), state)
        active &= ~state.where.off_track
    return torch.stack(pos), torch.stack(copy_err), torch.stack(mask)


def bc_epsilon(w, noise):
    root = Path("outputs/sweep_h200" if noise == 0 else f"outputs/sweep_h200_noise{noise:g}")
    vals = [json.loads(p.read_text())["train"]["val_mse"] for p in root.glob(f"bc_w{w:g}_N10000_seed*/report.json")]
    return float(np.mean(vals)) if vals else float("nan")


rows = []
for w in args.widths:
    clean_env = RacingEnv.from_split(tracks_dir(w) / "train.npz", car=CarConfig(steer_noise=0.0))
    starts = sample_starts(clean_env, args.cars, generator=torch.Generator().manual_seed(1))
    clean_pos, clean_copy, clean_mask = drive(clean_env, starts, seed=2)
    for noise in args.noises:
        if noise == 0:
            pos, copy_err, mask = clean_pos, clean_copy, clean_mask
        else:
            env = RacingEnv.from_split(tracks_dir(w) / "train.npz", car=CarConfig(steer_noise=noise))
            pos, copy_err, mask = drive(env, starts, seed=2)
        both = (mask & clean_mask)[20:]
        dev = (pos - clean_pos).norm(dim=-1)[20:][both].numpy()
        rows.append({
            "width": w, "noise": noise,
            "copy_mse": float(copy_err[mask].mean()),
            "copy_mse_after_step20": float(copy_err[20:][mask[20:]].mean()),
            "bc_epsilon_10k": bc_epsilon(w, noise),
            "path_dev_median_m": float(np.median(dev)),
            "path_dev_p95_m": float(np.quantile(dev, 0.95)),
            "path_dev_median_over_halfwidth": float(np.median(dev) / (w / 2)),
            "path_dev_p95_over_halfwidth": float(np.quantile(dev, 0.95) / (w / 2)),
        })
        print({k: (round(v, 7) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)

args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
with open(args.out_prefix.with_suffix(".csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

SURFACE, MUTED, GRID = "#fcfcfb", "#52514e", "#e4e3df"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0a2a52"]
widths = sorted(args.widths, reverse=True)
color = {w: RAMP[i % len(RAMP)] for i, w in enumerate(widths)}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURFACE)
for ax in axes:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xscale("symlog", linthresh=0.0005, linscale=0.5)
    ax.set_xlim(-0.0001, None)
    ax.set_xticks([0, 1e-3, 1e-2, 1e-1], ["0", "0.001", "0.01", "0.1"])
    ax.set_yscale("log")
    ax.set_xlabel("collection noise (symlog)")
for w in widths:
    sel = [r for r in rows if r["width"] == w]
    x = [r["noise"] for r in sel]
    axes[0].plot(x, [r["copy_mse_after_step20"] for r in sel], color=color[w], lw=1.8, marker="o", ms=4,
                 label=f"{w:g} m: copy the wheel angle")
    axes[0].plot(x, [r["bc_epsilon_10k"] for r in sel], color=color[w], lw=1, ls=(0, (3, 2)), marker="s", ms=3,
                 label=f"{w:g} m: BC held-out error, 10k")
    axes[1].plot(x, [max(r["path_dev_median_over_halfwidth"], 1e-9) for r in sel], color=color[w], lw=1.8,
                 marker="o", ms=4, label=f"{w:g} m median")
    axes[1].plot(x, [max(r["path_dev_p95_over_halfwidth"], 1e-9) for r in sel], color=color[w], lw=1,
                 ls=(0, (3, 2)), label=f"{w:g} m 95th pct")
axes[0].set_ylabel("mean squared error against the expert's label")
axes[0].set_title("Error of copying the wheel angle, vs. BC's held-out error", fontsize=10)
axes[1].set_ylabel("distance from the noise-free path / half-width")
axes[1].set_title("How far noisy expert rollouts leave the noise-free path (steps 20-200)", fontsize=10)
axes[0].legend(fontsize=6.5, frameon=False, ncol=2)
axes[1].legend(fontsize=6.5, frameon=False, ncol=2)
fig.suptitle("What small collection noise changes in the expert's data (expert rollouts of "
             f"{args.horizon} steps, {args.cars} starts per width)", fontsize=10)
fig.tight_layout()
fig.savefig(args.out_prefix.with_suffix(".png"), dpi=140, facecolor=SURFACE)
print(f"wrote {args.out_prefix.with_suffix('.csv')} and {args.out_prefix.with_suffix('.png')}")
