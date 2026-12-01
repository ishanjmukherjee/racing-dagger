"""Exchange-rate analysis and Figures 1-3 for the BC vs. DAgger sweep.

Reads every ``{bc,dagger}_w{width}_N{labels}_seed{seed}/report.json`` under
SWEEP_DIR and writes ``exchange_rate.json`` and three figures to OUT_DIR:

* Figure 1: crash-free rate against labels, one panel per track width,
* Figure 2: exchange rate R = BC labels / DAgger labels against performance
  level, one line per width, with 10th-90th percentile bands from resampling
  seeds. Open markers and triangles are lower bounds: DAgger already cleared
  the level at the smallest budget, or BC never reached it,
* Figure 3: each method's imitation error on its own driving states and on
  held-out training states.

The labels a method needs for a level come from its mean curve over seeds,
made non-decreasing in budget and interpolated on log labels. A level BC never
reaches gives a lower bound on R; a level both methods clear at the smallest
budget, or DAgger never reaches, gives none.

Usage: uv run python scripts/analyze_sweep.py SWEEP_DIR OUT_DIR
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

root, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

# runs[(method, width, labels)] -> list of dicts, one per seed
runs = defaultdict(list)
for report in sorted(root.glob("*/report.json")):
    m = re.match(r"(bc|dagger)_w([\d.]+)_N(\d+)_seed(\d+)", report.parent.name)
    r = json.loads(report.read_text())
    e = r["eval"]
    runs[(m[1], float(m[2]), int(m[3]))].append(
        {
            "seed": int(m[4]),
            "crash_free": e["crash_free"],
            "distance": e["distance_mean"],
            "learner_mse": e["learner_state_mse"],
            "val_mse": r["train"]["val_mse"],
            "train_seconds": r["train"].get("total_seconds_all_rounds", r["train"]["seconds"]),
            "env_steps": r["collection"]["env_steps"],
        }
    )

METHODS = ["bc", "dagger"]
WIDTHS = sorted({k[1] for k in runs}, reverse=True)
BUDGETS = sorted({k[2] for k in runs})
LEVELS = np.round(np.arange(0.30, 0.951, 0.05), 2)
rng = np.random.default_rng(0)


def curve(method, width, field="crash_free", resample=False):
    """Mean over seeds at each budget, made non-decreasing in budget."""
    ys = []
    for n in BUDGETS:
        vals = np.array([r[field] for r in runs[(method, width, n)]])
        if resample:
            vals = rng.choice(vals, size=len(vals), replace=True)
        ys.append(vals.mean())
    return np.maximum.accumulate(np.array(ys))


def labels_needed(ys, level):
    """Budget at which a non-decreasing curve first reaches `level`, interpolated on log N.

    Returns (value, kind): kind is "ok", "below" (reached at the smallest budget, so
    the true value is at most that), or "never" (not reached at the largest budget).
    """
    logn = np.log(BUDGETS)
    if ys[0] >= level:
        return BUDGETS[0], "below"
    if ys[-1] < level:
        return BUDGETS[-1], "never"
    j = int(np.argmax(ys >= level))
    frac = (level - ys[j - 1]) / (ys[j] - ys[j - 1])
    return float(np.exp(logn[j - 1] + frac * (logn[j] - logn[j - 1]))), "ok"


def exchange(width, resample=False):
    """R(p) per level: (value, kind) with kind in ok / lower (BC never got there) / none."""
    bc, dg = curve("bc", width, resample=resample), curve("dagger", width, resample=resample)
    res = []
    for p in LEVELS:
        nb, kb = labels_needed(bc, p)
        nd, kd = labels_needed(dg, p)
        if kd == "never" or kd == "below" and kb == "below":
            res.append((np.nan, "none"))  # DAgger never reaches it, or both reach it below the grid
        elif kb == "never":
            res.append((nb / nd, "lower"))  # BC needs more than the largest budget
        else:
            res.append((nb / nd, "ok" if kd == "ok" else "upper_d"))
    return res


summary = {}
for w in WIDTHS:
    point = exchange(w)
    boots = np.array([[v for v, k in exchange(w, resample=True)] for _ in range(1000)])
    summary[w] = {
        "levels": LEVELS.tolist(),
        "R": [v for v, _ in point],
        "kind": [k for _, k in point],
        "R_p10": np.nanpercentile(boots, 10, axis=0).tolist(),
        "R_p90": np.nanpercentile(boots, 90, axis=0).tolist(),
        "bc_curve": curve("bc", w).tolist(),
        "dagger_curve": curve("dagger", w).tolist(),
    }
(out / "exchange_rate.json").write_text(json.dumps(summary, indent=2) + "\n")

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
METHOD_COLOR = {"bc": "#2a78d6", "dagger": "#eb6834"}
METHOD_NAME = {"bc": "behavior cloning", "dagger": "DAgger (10 rounds)"}
# Ordinal blue ramp: lighter for wider (easier) tracks, darker for narrower.
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b", "#0a2a52"]
WIDTH_COLOR = {w: RAMP[i] for i, w in enumerate(WIDTHS)}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def budget_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(BUDGETS, [f"{n // 1000}k" for n in BUDGETS])
    ax.minorticks_off()
    ax.set_xlabel("expert labels")


# Figure 1: performance curves.
fig, axes = plt.subplots(1, len(WIDTHS), figsize=(4.2 * len(WIDTHS), 4), sharey=True, facecolor=SURFACE)
for ax, w in zip(axes, WIDTHS):
    style(ax)
    ax.axhline(100, color=MUTED, lw=1, ls=(0, (4, 3)))
    for method, shift in (("bc", 0.95), ("dagger", 1.05)):
        c = METHOD_COLOR[method]
        means, lo, hi = [], [], []
        for n in BUDGETS:
            v = 100 * np.array([r["crash_free"] for r in runs[(method, w, n)]])
            ax.scatter([n * shift] * len(v), v, s=22, color=c, alpha=0.4, edgecolor=SURFACE, lw=1, zorder=3)
            means.append(v.mean()); lo.append(v.min()); hi.append(v.max())
        ax.fill_between(BUDGETS, lo, hi, color=c, alpha=0.10, lw=0)
        ax.plot(BUDGETS, means, color=c, lw=2, marker="o", ms=7, mec=SURFACE, mew=1.5, zorder=4, label=METHOD_NAME[method])
    ax.set_title(f"track width {w:g} m", fontsize=10)
    ax.set_ylim(-4, 106)
    budget_axis(ax)
axes[0].set_ylabel("crash-free laps on test tracks (%)")
axes[0].legend(loc="lower right", fontsize=8, frameon=False)
fig.suptitle("Figure 1. Performance vs. labels. Dots: seeds; line: mean; band: seed range.", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig1_performance.png", dpi=140, facecolor=SURFACE)
plt.close(fig)

# Figure 2: exchange rate vs. performance level.
fig, ax = plt.subplots(figsize=(7, 4.6), facecolor=SURFACE)
style(ax)
ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(LEVELS[-1] * 100, 0.96, "R = 1: DAgger no better", color=MUTED, fontsize=8, va="top", ha="right")
for w in WIDTHS:
    s = summary[w]
    x = 100 * np.array(s["levels"])
    R = np.array(s["R"], dtype=float)
    kind = np.array(s["kind"])
    c = WIDTH_COLOR[w]
    ok = kind == "ok"
    if ok.any():
        ax.plot(x[ok], R[ok], color=c, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.2, label=f"width {w:g} m")
        p10, p90 = np.array(s["R_p10"]), np.array(s["R_p90"])
        ax.fill_between(x[ok], p10[ok], p90[ok], color=c, alpha=0.15, lw=0)
    # DAgger already cleared the level at the smallest budget, so its true
    # label count is lower and R is at least the value shown.
    early = kind == "upper_d"
    if early.any():
        ax.plot(x[early], R[early], color=c, lw=1.2, ls=(0, (2, 2)), marker="o", ms=6, mfc=SURFACE, mec=c, mew=1.5,
                label=f"width {w:g} m: at least (DAgger reached it at the smallest budget)")
    low = kind == "lower"
    if low.any():
        ax.scatter(x[low], R[low], marker="^", s=50, color=c, edgecolor=SURFACE, lw=1,
                   label=f"width {w:g} m: at least (BC never reaches it)", zorder=4)
ax.set_yscale("log")
ax.set_xlabel("performance level: crash-free laps (%)")
ax.set_ylabel("exchange rate R = BC labels / DAgger labels")
ax.legend(fontsize=7, frameon=False, loc="upper left")
ax.set_title("Figure 2. Labels BC needs per DAgger label to reach the same crash-free rate.\n"
             "Bands: 10th-90th percentile over seed bootstraps.", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig2_exchange_rate.png", dpi=140, facecolor=SURFACE)
plt.close(fig)

# Figure 3: imitation error on own states vs. held-out states.
fig, axes = plt.subplots(1, len(WIDTHS), figsize=(4.2 * len(WIDTHS), 4), sharey=True, facecolor=SURFACE)
for ax, w in zip(axes, WIDTHS):
    style(ax)
    for method in METHODS:
        c = METHOD_COLOR[method]
        gm = lambda f: [np.exp(np.mean(np.log([r[f] for r in runs[(method, w, n)]]))) for n in BUDGETS]
        ax.plot(BUDGETS, gm("learner_mse"), color=c, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.2,
                label=f"{METHOD_NAME[method]}: on its own driving states")
        ax.plot(BUDGETS, gm("val_mse"), color=c, lw=1.5, ls=(0, (2, 2)), marker="s", ms=4, mec=SURFACE, mew=1,
                label=f"{METHOD_NAME[method]}: on held-out training states")
    ax.set_yscale("log")
    ax.set_title(f"track width {w:g} m", fontsize=10)
    budget_axis(ax)
axes[0].set_ylabel("imitation error (mean squared steering)")
h, l = axes[-1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, frameon=False)
fig.suptitle("Figure 3. Imitation error, geometric mean over seeds. "
             "BC's held-out states are expert states; DAgger's mix expert and learner states.", fontsize=10)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(out / "fig3_imitation_error.png", dpi=140, facecolor=SURFACE)
plt.close(fig)

# Console table.
print(f"{'method':>7} {'width':>5} " + " ".join(f"{n // 1000:>5}k" for n in BUDGETS) + "   (mean crash-free over seeds)")
for w in WIDTHS:
    for method in METHODS:
        row = [100 * np.mean([r["crash_free"] for r in runs[(method, w, n)]]) for n in BUDGETS]
        print(f"{method:>7} {w:>5g} " + " ".join(f"{v:5.0f}%" for v in row))
print("\nexchange rate R(p):")
for w in WIDTHS:
    s = summary[w]
    cells = []
    for p, R, k in zip(s["levels"], s["R"], s["kind"]):
        if k == "none":
            continue
        cells.append(f"{int(p * 100)}%: {'>=' if k in ('lower', 'upper_d') else ''}{R:.1f}")
    print(f"  width {w:g} m: " + ", ".join(cells))
print(f"\nwrote figures and exchange_rate.json to {out}")
