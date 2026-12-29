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

from racing_dagger import plotstyle
from racing_dagger.plotstyle import GRID, MUTED, SURFACE
from racing_dagger.runs import run_files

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
    for npz in run_files(root, "disagreement.npz"):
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


RAMPS = {"bc": ["#86b6ef", "#2a78d6", "#123f78"], "dagger": ["#f6b38f", "#eb6834", "#a3410f"]}
NAME = {"bc": "BC", "dagger": "DAgger"}
YLABEL = {
    "A": "mean sq. disagreement at step t",
    "B": "disagreement summed to step T",
    "C": "fraction of cars still driving",
}
NCOLS = 3
plotstyle.setup()


def group_panels(n_groups, n_items, panel_h=1.9):
    """One subfigure per group with its items in rows of NCOLS panels, all sharing both axes.

    Returns the figure, the subfigures and, per group, the list of used axes. Tick labels show
    only on the left column and on the lowest panel of each column within a group. Axes are
    shared within a subfigure; `same_limits` makes the groups agree once the data is drawn.
    """
    rows = -(-n_items // NCOLS)
    fig = plt.figure(figsize=(plotstyle.WIDTH, 1.4 + n_groups * (0.6 + panel_h * rows)), facecolor=SURFACE,
                     layout="constrained")
    fig.get_layout_engine().set(w_pad=0.1)
    subfigs = fig.subfigures(n_groups, 1, squeeze=False)[:, 0]
    groups = []
    for sf in subfigs:
        sf.set_facecolor(SURFACE)
        flat = list(sf.subplots(rows, NCOLS, sharex=True, sharey=True, squeeze=False).flat)
        for ax in flat[n_items:]:
            ax.axis("off")
        for i, ax in enumerate(flat[:n_items]):
            ax.tick_params(labelbottom=i + NCOLS >= n_items, labelleft=i % NCOLS == 0)
        groups.append(flat[:n_items])
    return fig, subfigs, groups


def same_limits(groups):
    """Give every group the x and y limits that cover all of them."""
    for get, set_ in (("get_xlim", "set_xlim"), ("get_ylim", "set_ylim")):
        lims = [getattr(g[0], get)() for g in groups]
        lo, hi = min(l[0] for l in lims), max(l[1] for l in lims)
        for g in groups:
            getattr(g[0], set_)(lo, hi)


fig, subfigs, groups = group_panels(len(noises), len(widths))
t = np.arange(1, T + 1)
for r, noise in enumerate(noises):
    subfigs[r].suptitle(f"collection noise {noise:g}", fontsize=plotstyle.FONT)
    subfigs[r].supylabel(YLABEL[args.plot], fontsize=plotstyle.FONT, color=MUTED)
    for c, w in enumerate(widths):
        ax = groups[r][c]
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        for method in ("bc", "dagger"):
            for i, b in enumerate(budgets):
                g = agg.get((noise, method, w, b))
                if not g or g["cars"] == 0:
                    continue
                y = curve(g)
                ax.plot(t, y, color=RAMPS[method][min(i, 2)], lw=2,
                        label=f"{NAME[method]}, {b / 1000:g}k labels")
        ax.set_xscale(args.xscale)
        ax.set_yscale(args.yscale)
        ax.set_title(f"width {w:g} m")
same_limits(groups)
subfigs[-1].supxlabel("step of the lap (0.5 m each)" if args.plot != "B" else "step T of the lap (0.5 m each)",
                      fontsize=plotstyle.FONT, color=MUTED)
handles = dict(zip(*groups[0][0].get_legend_handles_labels()[::-1]))
# Budgets in columns, BC on the legend's first row and DAgger on its second.
labels = [f"{NAME[m]}, {b / 1000:g}k labels" for b in budgets for m in ("bc", "dagger")]
labels = [l for l in labels if l in handles]
version = ("crashed cars charged the maximum disagreement (4) for the rest of their lap"
           if args.crash_penalty else "averaged over cars still driving; crashed cars drop out")
if args.plot == "C":
    version = "all cars at the start; cars that crash or finish their lap drop out"
fig.suptitle(f"Plot {args.plot}: {YLABEL[args.plot]}, noise-free evaluation,\n"
             f"seeds pooled (25 BC, 5 DAgger). x axis {args.xscale}, y axis {args.yscale}.\n"
             + plotstyle.wrap(f"{version[0].upper() + version[1:]}.", 88))
plotstyle.legend_below(fig, [handles[l] for l in labels], labels, ncol=len(budgets))
plotstyle.save(fig, args.out)
print(f"wrote {args.out}")
