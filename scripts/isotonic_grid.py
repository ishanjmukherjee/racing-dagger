"""Isotonic fit against the raw mean crash-free rate, for several collection-noise levels in one grid.

Rows are noise levels, columns are track widths. For each method: the mean
over seeds at each budget (thin dashed line with crosses) and its isotonic
fit (thick line), the curve analyze_sweep.py reads labels needed from. The
shading between them is what the fit changes, and each panel notes the
largest change in percentage points.

Usage:
  uv run python scripts/isotonic_grid.py OUT.png NOISE=SWEEP_DIR [...] [--widths 3 2.5 2]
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

from racing_dagger import plotstyle
from racing_dagger.plotstyle import GRID, MUTED, SURFACE

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out", type=Path)
parser.add_argument("sweeps", nargs="+", help="NOISE=SWEEP_DIR")
parser.add_argument("--widths", type=float, nargs="+", help="track widths to show (default: all)")
args = parser.parse_args()
sweeps = [(float(a.split("=", 1)[0]), Path(a.split("=", 1)[1])) for a in args.sweeps]


def isotonic(ys):
    """Closest non-decreasing sequence in least squares (pool adjacent violators), as in analyze_sweep.py."""
    blocks = []
    for y in ys:
        blocks.append([float(y), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, c2 = blocks.pop()
            m1, c1 = blocks.pop()
            blocks.append([(m1 * c1 + m2 * c2) / (c1 + c2), c1 + c2])
    return np.concatenate([[m] * c for m, c in blocks])


data = {}
for noise, root in sweeps:
    runs = defaultdict(list)
    for report in root.glob("*/report.json"):
        m = re.match(r"(bc|dagger)_w([\d.]+)_N(\d+)_seed(\d+)$", report.parent.name)
        if m:
            runs[(m[1], float(m[2]), int(m[3]))].append(100 * json.loads(report.read_text())["eval"]["crash_free"])
    data[noise] = runs

noises = [n for n, _ in sweeps]
widths = args.widths or sorted({k[1] for runs in data.values() for k in runs}, reverse=True)

COLOR = {"bc": "#2a78d6", "dagger": "#eb6834"}
NAME = {"bc": "behavior cloning", "dagger": "DAgger"}
plotstyle.setup()
fig, axes = plt.subplots(len(noises), len(widths), figsize=(plotstyle.WIDTH, 2.25 * len(noises) + 1.6),
                         sharex=True, sharey=True, squeeze=False, facecolor=SURFACE, layout="constrained")
fig.get_layout_engine().set(w_pad=0.08)
for r, noise in enumerate(noises):
    runs = data[noise]
    for c, w in enumerate(widths):
        ax = axes[r, c]
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(100, color=MUTED, lw=0.9, ls=(0, (4, 3)))
        bs = sorted({k[2] for k in runs if k[1] == w and runs[("bc", w, k[2])] and runs[("dagger", w, k[2])]})
        change = {}
        for method in ("bc", "dagger"):
            col = COLOR[method]
            means = np.array([np.mean(runs[(method, w, n)]) for n in bs])
            fit = isotonic(means)
            change[method] = np.abs(fit - means).max() if len(bs) else 0.0
            ax.fill_between(bs, means, fit, color=col, alpha=0.22, lw=0, zorder=1)
            ax.plot(bs, means, color=col, lw=1, ls=(0, (3, 2)), marker="x", ms=5, mew=1.2, zorder=3)
            ax.plot(bs, fit, color=col, lw=2, zorder=2)
        numbers = f"BC {change['bc']:.1f}, DAgger {change['dagger']:.1f}"
        ax.set_xscale("log")
        ax.set_ylim(-5, 105)
        ax.set_yticks(range(0, 101, 25))
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1e3, 1e4, 1e5]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:g}k"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"width {w:g} m\n{numbers}" if r == 0 else numbers, fontsize=plotstyle.SMALL, color=MUTED)
        if r == 0:
            ax.title.set_color(plt.rcParams["text.color"])
        if c == 0:
            ax.set_ylabel(f"noise {noise:g}")
        if r == len(noises) - 1:
            ax.set_xlabel("expert labels")
handles = []
for m in ("bc", "dagger"):
    handles.append(plt.Line2D([], [], color=COLOR[m], lw=1, ls=(0, (3, 2)), marker="x", ms=5, mew=1.2,
                              label=f"{NAME[m]}: mean over seeds"))
    handles.append(plt.Line2D([], [], color=COLOR[m], lw=2, label=f"{NAME[m]}: isotonic fit"))
handles.append(plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=0.22, lw=0, label="what the fit changes"))
fig.supylabel("crash-free laps on test tracks (%), by collection noise", fontsize=plotstyle.FONT, color=MUTED)
fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
fig.suptitle(plotstyle.wrap("Isotonic fit vs. raw mean crash-free rate, one row per collection noise level\n"
                            "(the fit is the curve the exchange rate is read from; 200-step rollouts, evaluation "
                            "noise-free)\nAbove each panel: largest change the fit makes (points)"))
args.out.parent.mkdir(parents=True, exist_ok=True)
plotstyle.save(fig, args.out)
print(f"wrote {args.out}")
