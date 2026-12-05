"""Fitted growth exponent of cumulative disagreement against label budget.

Reads the fits written by scripts/disagreement_scaling.py, with crashed cars
charged the maximum loss for the rest of the drive, and plots the exponent k
of cumulative disagreement ~ T^k against the label budget for BC and DAgger:
one row per collection noise, one column per track width.

Usage:
  uv run python scripts/exponent_vs_labels.py SCALING_CSV OUT.png
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from racing_dagger import plotstyle
from racing_dagger.plotstyle import GRID, MUTED, SURFACE

scaling, out = Path(sys.argv[1]), Path(sys.argv[2])
k = {(float(r["noise"]), r["method"], float(r["width"]), int(r["budget"])): float(r["exponent_k"])
     for r in csv.DictReader(open(scaling)) if r["version"] == "crash_penalty"}
noises = sorted({x[0] for x in k})
widths = sorted({x[2] for x in k}, reverse=True)

COLOR = {"bc": "#2a78d6", "dagger": "#eb6834"}
NAME = {"bc": "BC", "dagger": "DAgger"}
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
for row, noise in enumerate(noises):
    sf = subfigs[row]
    sf.suptitle(f"collection noise {noise:g}", fontsize=plotstyle.FONT)
    sf.supylabel("exponent k", fontsize=plotstyle.FONT, color=MUTED)
    for col, w in enumerate(widths):
        ax = groups[row][col]
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xscale("log")
        for y in (1, 2):
            ax.axhline(y, color=MUTED, lw=1, ls=(0, (2, 2)), zorder=1)
        for method in ("bc", "dagger"):
            pts = sorted((x[3], v) for x, v in k.items() if x[:3] == (noise, method, w))
            if pts:
                ax.plot(*zip(*pts), color=COLOR[method], lw=2, marker="o", ms=5, mec=SURFACE, mew=0.8,
                        label=NAME[method], zorder=2)
        ax.set_title(f"width {w:g} m")
        if row == len(noises) - 1 and col + NCOLS >= len(widths):
            ax.set_xlabel("expert labels")
        if col % NCOLS == NCOLS - 1 or col == len(widths) - 1:
            for y, text in ((1, "linear"), (2, "quadratic")):
                ax.text(1.0, y, f" {text}", transform=ax.get_yaxis_transform(), color=MUTED,
                        fontsize=plotstyle.SMALL, va="center")
same_limits(groups)
for g in groups:
    g[0].set_ylim(0.85, 2.15)
handles, labels = groups[0][0].get_legend_handles_labels()
fig.suptitle(plotstyle.wrap("How cumulative disagreement grows with time on 4-lap drives: exponent k of a fit ~ T^k "
                            "up to step 2000, crashed cars charged the maximum disagreement (4) for the rest of the "
                            "drive. Seeds 0-4 pooled.", 88))
out.parent.mkdir(parents=True, exist_ok=True)
plotstyle.legend_below(fig, handles, labels, ncol=2)
plotstyle.save(fig, out)
print(f"wrote {out}")
