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

scaling, out = Path(sys.argv[1]), Path(sys.argv[2])
k = {(float(r["noise"]), r["method"], float(r["width"]), int(r["budget"])): float(r["exponent_k"])
     for r in csv.DictReader(open(scaling)) if r["version"] == "crash_penalty"}
noises = sorted({x[0] for x in k})
widths = sorted({x[2] for x in k}, reverse=True)

SURFACE, MUTED, GRID = "#fcfcfb", "#52514e", "#e4e3df"
COLOR = {"bc": "#2a78d6", "dagger": "#eb6834"}
NAME = {"bc": "BC", "dagger": "DAgger"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(len(noises), len(widths), figsize=(3.1 * len(widths), 3.3 * len(noises) + 1.1),
                         sharex=True, sharey=True, squeeze=False, facecolor=SURFACE)
for row, noise in enumerate(noises):
    for col, w in enumerate(widths):
        ax = axes[row, col]
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xscale("log")
        for y in (1, 2):
            ax.axhline(y, color=MUTED, lw=0.9, ls=(0, (2, 2)), zorder=1)
        for method in ("bc", "dagger"):
            pts = sorted((x[3], v) for x, v in k.items() if x[:3] == (noise, method, w))
            if pts:
                ax.plot(*zip(*pts), color=COLOR[method], lw=1.8, marker="o", ms=4.5, mec=SURFACE, mew=0.6,
                        label=NAME[method], zorder=2)
        if row == 0:
            ax.set_title(f"width {w:g} m", fontsize=11)
        if row == len(noises) - 1:
            ax.set_xlabel("expert labels")
        if col == 0:
            ax.set_ylabel(f"collection noise {noise:g}\nexponent k")
        if col == len(widths) - 1:
            for y, text in ((1, "linear"), (2, "quadratic")):
                ax.text(1.0, y, f" {text}", transform=ax.get_yaxis_transform(), color=MUTED, fontsize=8,
                        va="center")
axes[0, 0].set_ylim(0.85, 2.15)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=10, frameon=False)
fig.suptitle("How cumulative disagreement grows with time on 4-lap drives: exponent k of a fit ~ T^k up to step "
             "2000,\ncrashed cars charged the maximum disagreement (4) for the rest of the drive. "
             "Seeds 0-4 pooled.", fontsize=11)
fig.tight_layout(rect=(0, 0.05, 0.97, 0.94))
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=140, facecolor=SURFACE)
print(f"wrote {out}")
