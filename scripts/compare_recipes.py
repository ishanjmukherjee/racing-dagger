"""Compare two sweeps run with different training recipes.

Prints mean crash-free rates per method, width and budget for both, and for
the second sweep where behavior cloning's chosen checkpoint sits relative to
its lowest-validation one, and draws both sweeps' curves per width. Written
to compare choosing checkpoints by validation error (first sweep) against
driving on held-out training tracks (second).

Only widths and budgets present in both sweeps are compared. Optional
OLD_NAME and NEW_NAME label the two sweeps in the figure and table.

Usage: uv run python scripts/compare_recipes.py OLD_SWEEP_DIR NEW_SWEEP_DIR OUT.png [OLD_NAME NEW_NAME]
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

old_dir, new_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
old_name = sys.argv[4] if len(sys.argv) > 4 else "checkpoint by validation (old)"
new_name = sys.argv[5] if len(sys.argv) > 5 else "checkpoint by driving (new)"


def load(root):
    runs = defaultdict(list)
    for report in root.glob("*/report.json"):
        m = re.match(r"(bc|dagger)_w([\d.]+)_N(\d+)_seed(\d+)", report.parent.name)
        r = json.loads(report.read_text())
        runs[(m[1], float(m[2]), int(m[3]))].append(r)
    return runs


old, new = load(old_dir), load(new_dir)
common = set(old) & set(new)
widths = sorted({k[1] for k in common}, reverse=True)
budgets = sorted({k[2] for k in common if all((m, w, k[2]) in common for m in ("bc", "dagger") for w in widths)})


def cf(runs, key):
    return 100 * np.array([r["eval"]["crash_free"] for r in runs[key]])


print(f"{'method':>6} {'width':>5} | " + " ".join(f"{n // 1000:>3}k old->new" for n in budgets))
for w in widths:
    for method in ("bc", "dagger"):
        cells = []
        for n in budgets:
            a, b = cf(old, (method, w, n)), cf(new, (method, w, n))
            cells.append(f"{a.mean():4.0f}->{b.mean():3.0f}%")
        print(f"{method:>6} {w:>5g} | " + "  ".join(cells))

if all("val_best_step" in r["train"] for r in new[("bc", widths[0], budgets[0])]):
    print("\nBC checkpoint chosen vs. lowest-validation checkpoint in the second sweep (median over seeds):")
    for w in widths:
        for n in budgets:
            t = [r["train"] for r in new[("bc", w, n)]]
            print(f"  width {w:g} m, {n // 1000:>3}k labels: chosen step {np.median([x['best_step'] for x in t]) / 1000:5.1f}k, "
                  f"val-best step {np.median([x['val_best_step'] for x in t]) / 1000:5.1f}k")

plotstyle.setup()
# Three panels a row, but four as 2 x 2 rather than 3 + 1.
ncols = 2 if len(widths) == 4 else min(3, len(widths))
nrows = -(-len(widths) // ncols)
fig, grid = plt.subplots(nrows, ncols, figsize=(plotstyle.WIDTH, 2.0 + 3.0 * nrows), sharey=True, squeeze=False,
                         facecolor=SURFACE, layout="constrained")
for ax in grid.flat[len(widths):]:
    ax.axis("off")
axes = list(grid.flat)[:len(widths)]
lines = [
    ("bc", old, "#86b6ef", (0, (3, 2)), f"BC, {old_name}"),
    ("bc", new, "#2a78d6", "-", f"BC, {new_name}"),
    ("dagger", old, "#f4a582", (0, (3, 2)), f"DAgger, {old_name}"),
    ("dagger", new, "#eb6834", "-", f"DAgger, {new_name}"),
]
for ax, w in zip(axes, widths):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(100, color=MUTED, lw=1, ls=(0, (4, 3)))
    for method, runs, color, ls, label in lines:
        means = [cf(runs, (method, w, n)).mean() for n in budgets]
        ax.plot(budgets, means, color=color, ls=ls, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.2, label=label)
    ax.set_xscale("log")
    # Every budget is ticked; only round ones (1, 3 x a power of ten) are labeled, so labels don't run together.
    ax.set_xticks(budgets, [f"{n // 1000}k" if n in {m * 10**k for m in (1, 3) for k in range(3, 7)} else ""
                            for n in budgets])
    ax.minorticks_off()
    ax.set_xlabel("expert labels" if axes.index(ax) + ncols >= len(widths) else "")
    ax.set_title(f"track width {w:g} m")
    ax.set_ylim(-4, 106)
fig.supylabel("crash-free laps on test tracks (%), mean of 5 seeds", fontsize=plotstyle.FONT, color=MUTED)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False)
fig.suptitle(plotstyle.wrap(f"{old_name} (dashed) vs. {new_name} (solid)"))
plotstyle.save(fig, out)
print(f"\nwrote {out}")
