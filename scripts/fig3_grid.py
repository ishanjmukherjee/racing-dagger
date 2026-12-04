"""The imitation-error figure for several collection-noise levels in one grid, against labels.

Rows are noise levels, columns are track widths. Each panel shows, per method,
two measures of disagreement with the expert (mean squared difference between
the policy's clipped steering and the expert's label), as geometric means
over seeds:

* on held-out training states (validation error of the chosen checkpoint):
  for behavior cloning these are expert states, the epsilon of the bounds;
  for DAgger they are its aggregated expert and learner states,
* on the policy's own states while driving noise-free on test tracks, averaged
  over every step driven.

The bounds limit the second by up to about T times the first for behavior
cloning and keep them close for DAgger, so the vertical gap between a
method's two lines is the measured covariate shift.

Two more figures show the spread across seeds, one per error type
(OUT with ``_own_spread`` and ``_heldout_spread`` added): the geometric mean
as a line and the 10th-90th percentile across seeds as a band. With 5 DAgger
seeds that band is close to their full range.

A combined figure (``_spread_combined``) puts all four series and their
spreads in one grid. Each method keeps its hue, dark for its own driving
states and light for held-out training states. Own-state spread is a filled
band; held-out spread is an outlined band with no fill, so the two stay
separable where they overlap.

Usage: uv run python scripts/fig3_grid.py OUT.png NOISE=SWEEP_DIR [NOISE=SWEEP_DIR ...]
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

out = Path(sys.argv[1])
sweeps = [(float(a.split("=", 1)[0]), Path(a.split("=", 1)[1])) for a in sys.argv[2:]]

data = {}  # noise -> (method, width, budget) -> {"learner": [...], "val": [...]}
for noise, root in sweeps:
    runs = defaultdict(lambda: {"learner": [], "val": []})
    for report in root.glob("*/report.json"):
        m = re.match(r"(bc|dagger)_w([\d.]+)_N(\d+)_seed(\d+)", report.parent.name)
        r = json.loads(report.read_text())
        runs[(m[1], float(m[2]), int(m[3]))]["learner"].append(r["eval"]["learner_state_mse"])
        runs[(m[1], float(m[2]), int(m[3]))]["val"].append(r["train"]["val_mse"])
    data[noise] = runs

noises = [n for n, _ in sweeps]
widths = sorted({k[1] for runs in data.values() for k in runs}, reverse=True)


def gmean(xs):
    xs = np.asarray(xs, dtype=float)
    xs = xs[xs > 0]
    return float(np.exp(np.log(xs).mean())) if len(xs) else np.nan


SURFACE, MUTED, GRID = "#fcfcfb", "#52514e", "#e4e3df"
COLOR = {"bc": "#2a78d6", "dagger": "#eb6834"}
NAME = {"bc": "behavior cloning", "dagger": "DAgger"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(len(noises), len(widths), figsize=(2.9 * len(widths), 2.5 * len(noises)),
                         sharex=True, sharey=True, squeeze=False, facecolor=SURFACE)
major = {m * 10**k for m in (1, 3) for k in range(2, 7)}
for r, noise in enumerate(noises):
    runs = data[noise]
    for c, w in enumerate(widths):
        ax = axes[r, c]
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        bs = sorted({k[2] for k in runs if k[1] == w and runs[("bc", w, k[2])]["learner"]
                     and runs[("dagger", w, k[2])]["learner"]})
        for method in ("bc", "dagger"):
            ax.plot(bs, [gmean(runs[(method, w, n)]["learner"]) for n in bs], color=COLOR[method], lw=1.8,
                    marker="o", ms=3.5, mec=SURFACE, mew=0.8, label=f"{NAME[method]}: own driving states")
            ax.plot(bs, [gmean(runs[(method, w, n)]["val"]) for n in bs], color=COLOR[method], lw=1.2,
                    ls=(0, (2, 2)), marker="s", ms=2.5, label=f"{NAME[method]}: held-out training states")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(bs, [(f"{n / 1000:g}k" if n >= 1000 else str(n)) if n in major else "" for n in bs])
        ax.minorticks_off()
        if r == 0:
            ax.set_title(f"width {w:g} m", fontsize=10)
        if c == 0:
            ax.set_ylabel(f"noise {noise:g}\nsteering MSE vs. expert")
        if r == len(noises) - 1:
            ax.set_xlabel("expert labels")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
fig.suptitle("Imitation error across collection noise: disagreement with the expert, geometric mean over seeds "
             "(25 BC, 5 DAgger).\nEvaluation is noise-free. BC's held-out states are expert states; "
             "DAgger's mix expert and learner states.", fontsize=10)
fig.tight_layout(rect=(0, 0.03, 1, 0.965))
fig.savefig(out, dpi=140, facecolor=SURFACE)

# Spread figures: one per error type, geometric mean with a 10th-90th percentile band.
SPREAD = {"own": ("learner", "on its own noise-free driving states"),
          "heldout": ("val", "on held-out training states (expert states for BC; mixed for DAgger)")}
for key, (field, what) in SPREAD.items():
    fig, axes = plt.subplots(len(noises), len(widths), figsize=(2.9 * len(widths), 2.5 * len(noises)),
                             sharex=True, sharey=True, squeeze=False, facecolor=SURFACE)
    for r, noise in enumerate(noises):
        runs = data[noise]
        for c, w in enumerate(widths):
            ax = axes[r, c]
            ax.set_facecolor(SURFACE)
            ax.grid(True, color=GRID, lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            bs = sorted({k[2] for k in runs if k[1] == w and runs[("bc", w, k[2])][field]
                         and runs[("dagger", w, k[2])][field]})
            for method in ("bc", "dagger"):
                vals = [np.asarray(runs[(method, w, n)][field], dtype=float) for n in bs]
                vals = [v[v > 0] for v in vals]
                lo = [np.percentile(v, 10) for v in vals]
                hi = [np.percentile(v, 90) for v in vals]
                ax.fill_between(bs, lo, hi, color=COLOR[method], alpha=0.18, lw=0)
                ax.plot(bs, [gmean(v) for v in vals], color=COLOR[method], lw=1.8, marker="o", ms=3.5,
                        mec=SURFACE, mew=0.8,
                        label=f"{NAME[method]}: geometric mean ({'25' if method == 'bc' else '5'} seeds)")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(bs, [(f"{n / 1000:g}k" if n >= 1000 else str(n)) if n in major else "" for n in bs])
            ax.minorticks_off()
            if r == 0:
                ax.set_title(f"width {w:g} m", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"noise {noise:g}\nsteering MSE vs. expert")
            if r == len(noises) - 1:
                ax.set_xlabel("expert labels")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=0.18, lw=0))
    labels.append("10th-90th percentile across seeds")
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"Disagreement with the expert {what}, by collection noise.\n"
                 "Line: geometric mean over seeds; band: 10th-90th percentile across seeds. Evaluation is noise-free.",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.965))
    spread_out = out.with_name(f"{out.stem}_{key}_spread{out.suffix}")
    fig.savefig(spread_out, dpi=140, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {spread_out}")

# Combined spread figure: all four series in one grid.
SHADE = {("bc", "learner"): "#1c5cab", ("bc", "val"): "#86b6ef",
         ("dagger", "learner"): "#b8461c", ("dagger", "val"): "#f4a582"}
fig, axes = plt.subplots(len(noises), len(widths), figsize=(2.9 * len(widths), 2.5 * len(noises)),
                         sharex=True, sharey=True, squeeze=False, facecolor=SURFACE)
for r, noise in enumerate(noises):
    runs = data[noise]
    for c, w in enumerate(widths):
        ax = axes[r, c]
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        bs = sorted({k[2] for k in runs if k[1] == w and runs[("bc", w, k[2])]["learner"]
                     and runs[("dagger", w, k[2])]["learner"]})
        for method in ("bc", "dagger"):
            for field in ("val", "learner"):
                col = SHADE[(method, field)]
                vals = [np.asarray(runs[(method, w, n)][field], dtype=float) for n in bs]
                vals = [v[v > 0] for v in vals]
                lo = [np.percentile(v, 10) for v in vals]
                hi = [np.percentile(v, 90) for v in vals]
                if field == "learner":
                    ax.fill_between(bs, lo, hi, color=col, alpha=0.2, lw=0)
                    ax.plot(bs, [gmean(v) for v in vals], color=col, lw=1.8, zorder=4)
                else:
                    ax.plot(bs, lo, color=col, lw=0.9, ls=(0, (1, 1.5)), zorder=3)
                    ax.plot(bs, hi, color=col, lw=0.9, ls=(0, (1, 1.5)), zorder=3)
                    ax.plot(bs, [gmean(v) for v in vals], color=col, lw=1.5, ls=(0, (4, 2)), zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(bs, [(f"{n / 1000:g}k" if n >= 1000 else str(n)) if n in major else "" for n in bs])
        ax.minorticks_off()
        if r == 0:
            ax.set_title(f"width {w:g} m", fontsize=10)
        if c == 0:
            ax.set_ylabel(f"noise {noise:g}\nsteering MSE vs. expert")
        if r == len(noises) - 1:
            ax.set_xlabel("expert labels")
legend = []
for method in ("bc", "dagger"):
    legend += [
        (plt.Line2D([], [], color=SHADE[(method, "learner")], lw=1.8),
         f"{NAME[method]}: own driving states (filled band)"),
        (plt.Line2D([], [], color=SHADE[(method, "val")], lw=1.5, ls=(0, (4, 2))),
         f"{NAME[method]}: held-out training states (outlined band)"),
    ]
fig.legend([h for h, _ in legend], [l for _, l in legend], loc="lower center", ncol=4, fontsize=8, frameon=False)
fig.suptitle("Disagreement with the expert, by collection noise. Lines: geometric mean over seeds (25 BC, 5 DAgger); "
             "bands: 10th-90th percentile across seeds.\nBC's held-out states are expert states; DAgger's mix expert "
             "and learner states. Evaluation is noise-free.", fontsize=10)
fig.tight_layout(rect=(0, 0.03, 1, 0.965))
combined_out = out.with_name(f"{out.stem}_spread_combined{out.suffix}")
fig.savefig(combined_out, dpi=140, facecolor=SURFACE)
plt.close(fig)
print(f"wrote {combined_out}")

print("ratio of own-state to held-out error, geometric mean over budgets:")
print(f"{'noise':>5} | " + " ".join(f"{'w' + format(w, 'g'):>13}" for w in widths))
for noise in noises:
    runs = data[noise]
    cells = []
    for w in widths:
        bs = sorted({k[2] for k in runs if k[1] == w})
        ratio = {m: gmean([gmean(runs[(m, w, n)]["learner"]) / gmean(runs[(m, w, n)]["val"]) for n in bs])
                 for m in ("bc", "dagger")}
        cells.append(f"{ratio['bc']:5.1f} / {ratio['dagger']:5.1f}")
    print(f"{noise:>5g} | " + " ".join(f"{c:>13}" for c in cells) + "   (BC / DAgger)")
print(f"wrote {out}")
