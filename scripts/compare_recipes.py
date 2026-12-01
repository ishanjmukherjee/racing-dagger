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

SURFACE, MUTED, GRID = "#fcfcfb", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, len(widths), figsize=(4.2 * len(widths), 4), sharey=True, facecolor=SURFACE)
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
    ax.set_xticks(budgets, [f"{n // 1000}k" for n in budgets])
    ax.minorticks_off()
    ax.set_xlabel("expert labels")
    ax.set_title(f"track width {w:g} m", fontsize=10)
    ax.set_ylim(-4, 106)
axes[0].set_ylabel("crash-free laps on test tracks (%), mean of 5 seeds")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
fig.suptitle(f"{old_name} (dashed) vs. {new_name} (solid)", fontsize=10)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(out, dpi=140, facecolor=SURFACE)
print(f"\nwrote {out}")
