"""Crash-free rate against labels for several collection-noise levels in one grid.

Rows are noise levels, columns are track widths. Each panel shows behavior
cloning and DAgger as the mean over seeds, as in analyze_sweep.py's
per-sweep performance figure, with the 10th-90th percentile across seeds
as a band if --bands is given (BC has 25 seeds and DAgger 5, so a full
range would be wider for BC by seed count alone). Open markers are DAgger budgets too small for 10 rounds.

Usage:
  uv run python scripts/performance_grid.py OUT.png NOISE=SWEEP_DIR [...] [--widths 3 2.5 2] [--bands]
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out", type=Path)
parser.add_argument("sweeps", nargs="+", help="NOISE=SWEEP_DIR")
parser.add_argument("--widths", type=float, nargs="+", help="track widths to show (default: all)")
parser.add_argument("--bands", action="store_true", help="shade the 10th-90th percentile across seeds")
args = parser.parse_args()
out = args.out
sweeps = [(float(a.split("=", 1)[0]), Path(a.split("=", 1)[1])) for a in args.sweeps]

data, rounds = {}, {}
for noise, root in sweeps:
    runs = defaultdict(list)
    for report in root.glob("*/report.json"):
        m = re.match(r"(bc|dagger)_w([\d.]+)_N(\d+)_seed(\d+)$", report.parent.name)
        if not m:
            continue
        r = json.loads(report.read_text())
        key = (m[1], float(m[2]), int(m[3]))
        runs[key].append(100 * r["eval"]["crash_free"])
        if m[1] == "dagger":
            rounds[(noise,) + key] = r.get("rounds_used", 10)
    data[noise] = runs

noises = [n for n, _ in sweeps]
widths = args.widths or sorted({k[1] for runs in data.values() for k in runs}, reverse=True)

SURFACE, MUTED, GRID = "#fcfcfb", "#52514e", "#e4e3df"
COLOR = {"bc": "#2a78d6", "dagger": "#eb6834"}
NAME = {"bc": "behavior cloning", "dagger": "DAgger"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(len(noises), len(widths), figsize=(3.6 * len(widths), 2.2 * len(noises) + 1.0),
                         sharex=True, sharey=True, squeeze=False, facecolor=SURFACE)
for r, noise in enumerate(noises):
    for c, w in enumerate(widths):
        ax = axes[r, c]
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(100, color=MUTED, lw=0.9, ls=(0, (4, 3)))
        for method in ("bc", "dagger"):
            budgets = sorted(b for (m, ww, b) in data[noise] if m == method and ww == w)
            if not budgets:
                continue
            vals = [data[noise][(method, w, b)] for b in budgets]
            mean = [np.mean(v) for v in vals]
            if args.bands:
                ax.fill_between(budgets, [np.percentile(v, 10) for v in vals], [np.percentile(v, 90) for v in vals],
                                color=COLOR[method], alpha=0.12, lw=0)
            ax.plot(budgets, mean, color=COLOR[method], lw=2, label=NAME[method])
            for b, y in zip(budgets, mean):
                few = method == "dagger" and rounds.get((noise, method, w, b), 10) < 10
                ax.plot(b, y, "o", ms=3.6, color=COLOR[method], mfc=SURFACE if few else COLOR[method], mew=1.1)
        ax.set_xscale("log")
        ax.set_ylim(-5, 105)
        ax.set_yticks(range(0, 101, 20))
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1e3, 1e4, 1e5]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:g}k"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if r == 0:
            ax.set_title(f"width {w:g} m", fontsize=10)
        if c == 0:
            ax.set_ylabel(f"noise {noise:g}\ncrash-free (%)")
        if r == len(noises) - 1:
            ax.set_xlabel("expert labels")
handles = [plt.Line2D([], [], color=COLOR[m], lw=1.6, marker="o", ms=4, label=NAME[m]) for m in ("bc", "dagger")]
handles.append(plt.Line2D([], [], color=COLOR["dagger"], lw=0, marker="o", ms=4, mfc=SURFACE, mew=1.1,
                          label="DAgger with fewer than 10 rounds (small budget)"))
if args.bands:
    handles.append(plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=0.15, lw=0, label="10th-90th percentile across seeds"))
fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9, frameon=False)
fig.suptitle("Crash-free laps on test tracks vs. labels, mean over seeds, one row per collection noise level\n"
             "(200-step rollouts; evaluation noise-free)", fontsize=11)
fig.tight_layout(rect=(0, 0.035, 1, 1))
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=140, facecolor=SURFACE)
print(f"wrote {out}")
