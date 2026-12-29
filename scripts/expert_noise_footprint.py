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
writes OUT_PREFIX.csv and OUT_PREFIX.png. The figure shows only --plot-widths;
--replot redraws it from an existing OUT_PREFIX.csv without simulating.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from racing_dagger import plotstyle
from racing_dagger.car import CarConfig
from racing_dagger.plotstyle import GRID, MUTED, SURFACE
from racing_dagger.rollout import RacingEnv, _where, sample_starts
from racing_dagger.runs import load_reports

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out_prefix", type=Path)
parser.add_argument("--noises", type=float, nargs="+", default=[0, 0.0005, 0.002, 0.005, 0.01, 0.025, 0.2])
parser.add_argument("--widths", type=float, nargs="+", default=[8, 3, 2.75, 2.5, 2.25, 2])
parser.add_argument("--cars", type=int, default=1000)
parser.add_argument("--horizon", type=int, default=200)
parser.add_argument("--plot-widths", type=float, nargs="+", default=[8, 3, 2])
parser.add_argument("--replot", action="store_true")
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
    vals = [r["train"]["val_mse"] for name, r in load_reports(root).items() if name.startswith(f"bc_w{w:g}_N10000_seed")]
    return float(np.mean(vals)) if vals else float("nan")


if args.replot:
    with open(args.out_prefix.with_suffix(".csv")) as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
else:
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

RAMP = ["#86b6ef", "#2a78d6", "#0a2a52"]
widths = sorted(args.plot_widths, reverse=True)
color = {w: RAMP[i % len(RAMP)] for i, w in enumerate(widths)}
plotstyle.setup()
fig, axes = plt.subplots(1, 2, figsize=(plotstyle.WIDTH, 6.0), facecolor=SURFACE, layout="constrained")
for ax in axes:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("collection noise (fraction of full lock)")
    # A tick at every simulated noise level, written as a plain decimal; every other label is set
    # a line lower, so that neighbours a third of a decade apart (0.005 and 0.01) do not collide.
    levels = sorted({r["noise"] for r in rows if r["noise"] > 0})
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(levels))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, i: ("\n" if i % 2 else "") + f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
# Track shapes do not depend on width, so the copying error is the same on every width.
copy = [r for r in rows if r["width"] == widths[0] and r["noise"] > 0]
axes[0].plot([r["noise"] for r in copy], [r["copy_mse_after_step20"] for r in copy], color="#eb6834", lw=2.6,
             marker="o", ms=6, label="copy the wheel angle (any width)")
for w in widths:
    sel = [r for r in rows if r["width"] == w and r["noise"] > 0]
    x = [r["noise"] for r in sel]
    axes[0].plot(x, [r["bc_epsilon_10k"] for r in sel], color=color[w], lw=1.8, marker="s", ms=5,
                 label=f"BC held-out error at 10k labels, {w:g} m")
    axes[1].plot(x, [r["path_dev_median_over_halfwidth"] for r in sel], color=color[w], lw=2.2, marker="o", ms=6,
                 label=f"{w:g} m")
zero = rows[[r["noise"] for r in rows].index(0)]["copy_mse_after_step20"]
axes[0].axhline(zero, color="#eb6834", lw=1.1, ls=(0, (2, 2)))
axes[0].set_ylabel("mean squared error\nagainst the expert's label")
axes[0].set_title("Copying the wheel angle stops\npaying off above ~0.005\n(dotted: copying error at noise 0)")
axes[1].set_ylabel("median distance from the\nnoise-free path / half-width")
axes[1].set_title("How far noisy expert rollouts\nleave the noise-free path\n(steps 20-200)")
# The left panel's legend, under both panels where its long entries fit in two columns.
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
axes[1].legend(loc="upper left", frameon=False, title="track width")
fig.suptitle("What small collection noise changes in the expert's data")
plotstyle.save(fig, args.out_prefix.with_suffix(".png"))
print(f"wrote {args.out_prefix.with_suffix('.csv')} and {args.out_prefix.with_suffix('.png')}")
