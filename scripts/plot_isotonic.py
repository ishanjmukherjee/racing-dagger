"""Seed scatter with the isotonic fit the exchange rate is computed from.

For each track width and method: every seed's crash-free rate at each budget
(dots), the mean over seeds (crosses joined by a thin dashed line), and the
isotonic fit of those means (thick line with markers). The fit is drawn as straight segments on the log
budget axis, which is exactly the curve ``analyze_sweep.py`` reads labels
needed from: it interpolates linearly in log(labels) between fitted budgets.

Usage: uv run python scripts/plot_isotonic.py SWEEP_DIR OUT.png [TITLE_TAG]
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from racing_dagger import plotstyle
from racing_dagger.plotstyle import GRID, MUTED, SURFACE

root, out = Path(sys.argv[1]), Path(sys.argv[2])
tag = f" [{sys.argv[3]}]" if len(sys.argv) > 3 else ""

runs = defaultdict(list)  # (method, width, budget) -> crash-free % per seed
for report in root.glob("*/report.json"):
    m = re.match(r"(bc|dagger)_w([\d.]+)_N(\d+)_seed(\d+)", report.parent.name)
    runs[(m[1], float(m[2]), int(m[3]))].append(100 * json.loads(report.read_text())["eval"]["crash_free"])

widths = sorted({k[1] for k in runs}, reverse=True)


def budgets(w):
    return sorted({k[2] for k in runs if k[1] == w and runs[("bc", w, k[2])] and runs[("dagger", w, k[2])]})


def isotonic(ys):
    """Closest non-decreasing sequence in least squares (pool adjacent violators)."""
    blocks = []
    for y in ys:
        blocks.append([float(y), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, c2 = blocks.pop()
            m1, c1 = blocks.pop()
            blocks.append([(m1 * c1 + m2 * c2) / (c1 + c2), c1 + c2])
    return np.concatenate([[m] * c for m, c in blocks])


COLOR = {"bc": "#2a78d6", "dagger": "#eb6834"}
NAME = {"bc": "behavior cloning", "dagger": "DAgger"}
SHIFT = {"bc": 0.96, "dagger": 1.04}
plotstyle.setup()
# Three panels a row, but four as 2 x 2 rather than 3 + 1.
ncols = 2 if len(widths) == 4 else min(3, len(widths))
nrows = -(-len(widths) // ncols)
fig, grid = plt.subplots(nrows, ncols, figsize=(plotstyle.WIDTH, 1.6 + 3.0 * nrows), sharey=True, squeeze=False,
                         facecolor=SURFACE, layout="constrained")
axes = list(grid.flat)
for ax in axes[len(widths):]:
    ax.axis("off")

major = {m * 10**k for m in (1, 3) for k in range(2, 7)}
for ax, w in zip(axes, widths):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(100, color=MUTED, lw=1, ls=(0, (4, 3)))
    bs = budgets(w)
    for method in ("bc", "dagger"):
        c = COLOR[method]
        means = []
        for n in bs:
            v = runs[(method, w, n)]
            ax.scatter([n * SHIFT[method]] * len(v), v, s=14, color=c, alpha=0.35, lw=0, zorder=2)
            means.append(np.mean(v))
        ax.plot(np.array(bs) * SHIFT[method], means, color=c, lw=1, ls=(0, (3, 2)), marker="x", ms=6, mew=1.4,
                zorder=3, label=f"{NAME[method]}: mean over seeds")
        fit = isotonic(means)
        ax.plot(bs, fit, color=c, lw=2, marker="o", ms=5, mec=SURFACE, mew=1, zorder=4,
                label=f"{NAME[method]}: isotonic fit")
    ax.set_xscale("log")
    ax.set_xticks(bs, [(f"{n / 1000:g}k" if n >= 1000 else str(n)) if n in major else "" for n in bs])
    ax.minorticks_off()
    ax.set_ylim(-4, 106)
    ax.set_title(f"track width {w:g} m")
    ax.set_xlabel("expert labels" if axes.index(ax) + ncols >= len(widths) else "")
fig.supylabel("crash-free laps on test tracks (%)", fontsize=plotstyle.FONT, color=MUTED)
handles, labels = axes[0].get_legend_handles_labels()
handles += [plt.Line2D([], [], ls="", marker="o", ms=4, color=MUTED, alpha=0.5)]
labels += ["one seed"]
fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
fig.suptitle(plotstyle.wrap("Isotonic fit of mean crash-free rate, drawn straight on the log budget axis as the "
                            "analysis interpolates it" + tag))
plotstyle.save(fig, out)
print(f"wrote {out}")
