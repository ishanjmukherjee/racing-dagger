"""Disagreement with the expert along the evaluation drive, from ``disagreement.npz`` files.

The theory's epsilon is per-step disagreement with the expert, and its bounds
say total disagreement along a learner's own drive grows like T epsilon for
DAgger but up to T^2 epsilon for behavior cloning. This plots, per collection
noise (rows) and track width (columns), for behavior cloning (blue) and DAgger
(orange) at a few label budgets (lighter for fewer labels), pooled over seeds:

* plot A: mean squared steering disagreement at step t,
* plot B: that disagreement added up over steps 1 to T,
* plot C: fraction of cars still driving at step t.

By default the average at each step is over the cars still driving, so a car
that crashes drops out. With ``--crash-penalty``, a crashed car instead stays
in the average at the largest possible disagreement, 4 (clipped commands two
apart, squared), until it would have finished its lap; cars that finish their
lap leave the average either way. The two bracket the theory's accounting,
which charges a failed learner on every remaining step.

Usage:
  uv run python scripts/plot_disagreement_time.py OUT.png NOISE=SWEEP_DIR [...]
      [--plot A|B|C] [--xscale linear|log] [--yscale linear|log]
      [--crash-penalty] [--budgets 1000 10000 100000] [--t-max 900]
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MAX_DISAGREEMENT = 4.0

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out", type=Path)
parser.add_argument("sweeps", nargs="+", help="NOISE=SWEEP_DIR")
parser.add_argument("--plot", choices=["A", "B", "C"], default="B")
parser.add_argument("--xscale", choices=["linear", "log"], default="linear")
parser.add_argument("--yscale", choices=["linear", "log"], default="linear")
parser.add_argument("--crash-penalty", action="store_true")
parser.add_argument("--budgets", type=int, nargs="+", default=[1000, 10000, 100000])
parser.add_argument("--t-max", type=int, default=900)
args = parser.parse_args()
T = args.t_max

# (noise, method, width, budget) -> summed per-step arrays over all seeds' cars.
agg = defaultdict(lambda: {"err": np.zeros(T), "active": np.zeros(T), "crashed_in_lap": np.zeros(T), "cars": 0})
noises = []
for item in args.sweeps:
    noise, root = float(item.split("=", 1)[0]), Path(item.split("=", 1)[1])
    noises.append(noise)
    for npz in root.glob("*/disagreement.npz"):
        m = re.match(r"(bc|dagger)_w([\d.]+)_N(\d+)_seed(\d+)", npz.parent.name)
        if int(m[3]) not in args.budgets:
            continue
        d = np.load(npz)
        g = agg[(noise, m[1], float(m[2]), int(m[3]))]
        n = min(T, len(d["step_active"]))
        g["err"][:n] += d["step_sq_error_sum"][:n]
        g["active"][:n] += d["step_active"][:n]
        g["cars"] += len(d["crashed"])
        # A car that crashed after step c would have driven steps c+1 .. lap_steps.
        diff = np.zeros(T + 1)
        for c, lap in zip(d["crash_step"][d["crashed"]], d["lap_steps"][d["crashed"]]):
            lo, hi = int(c), min(int(lap), T)
            if lo < hi:
                diff[lo] += 1
                diff[hi] -= 1
        g["crashed_in_lap"] += np.cumsum(diff)[:T]

widths = sorted({k[2] for k in agg}, reverse=True)
budgets = sorted(args.budgets)


def curve(g):
    if args.plot == "C":
        return g["active"] / g["cars"]
    if args.crash_penalty:
        num = g["err"] + MAX_DISAGREEMENT * g["crashed_in_lap"]
        den = g["active"] + g["crashed_in_lap"]
    else:
        num, den = g["err"], g["active"]
    with np.errstate(invalid="ignore", divide="ignore"):
        per_step = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    return per_step if args.plot == "A" else np.nancumsum(per_step)


SURFACE, MUTED, GRID = "#fcfcfb", "#52514e", "#e4e3df"
RAMPS = {"bc": ["#86b6ef", "#2a78d6", "#123f78"], "dagger": ["#f6b38f", "#eb6834", "#a3410f"]}
NAME = {"bc": "BC", "dagger": "DAgger"}
YLABEL = {
    "A": "mean sq. disagreement at step t",
    "B": "disagreement summed to step T",
    "C": "fraction of cars still driving",
}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(len(noises), len(widths), figsize=(3.0 * len(widths), 2.8 * len(noises)),
                         sharex=True, sharey=True, squeeze=False, facecolor=SURFACE)
t = np.arange(1, T + 1)
for r, noise in enumerate(noises):
    for c, w in enumerate(widths):
        ax = axes[r, c]
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        for method in ("bc", "dagger"):
            for i, b in enumerate(budgets):
                g = agg.get((noise, method, w, b))
                if not g or g["cars"] == 0:
                    continue
                y = curve(g)
                ax.plot(t, y, color=RAMPS[method][min(i, 2)], lw=1.6,
                        label=f"{NAME[method]}, {b / 1000:g}k labels")
        ax.set_xscale(args.xscale)
        ax.set_yscale(args.yscale)
        if r == 0:
            ax.set_title(f"width {w:g} m", fontsize=10)
        if c == 0:
            ax.set_ylabel(f"noise {noise:g}\n{YLABEL[args.plot]}")
        if r == len(noises) - 1:
            ax.set_xlabel("step of the lap (0.5 m each)" if args.plot != "B" else "step T of the lap (0.5 m each)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
version = ("crashed cars charged the maximum disagreement (4) for the rest of their lap"
           if args.crash_penalty else "averaged over cars still driving; crashed cars drop out")
if args.plot == "C":
    version = "all cars at the start; cars that crash or finish their lap drop out"
fig.suptitle(f"Plot {args.plot}: {YLABEL[args.plot]}, noise-free evaluation, seeds pooled (25 BC, 5 DAgger).\n"
             f"{version[0].upper() + version[1:]}. x axis {args.xscale}, y axis {args.yscale}.", fontsize=10)
fig.tight_layout(rect=(0, 0.05, 1, 0.95))
fig.savefig(args.out, dpi=140, facecolor=SURFACE)
print(f"wrote {args.out}")
