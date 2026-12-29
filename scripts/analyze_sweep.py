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
made non-decreasing in budget by isotonic regression and interpolated on log
labels. A level BC never
reaches gives a lower bound on R; a level both methods clear at the smallest
budget, or DAgger never reaches, gives none.

With ``--simple-fig1``, Figure 1 leaves out the dots for single seeds, the
hollow markers for DAgger budgets too small for 10 rounds, and all but the
start of its title, and is also drawn in the shape of a link preview image, as
``fig1_performance_wide.png``.

Usage: uv run python scripts/analyze_sweep.py SWEEP_DIR OUT_DIR [TITLE_TAG] [--simple-fig1]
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

from racing_dagger import plotstyle
from racing_dagger.plotstyle import GRID, INK, MUTED, SURFACE

args = [a for a in sys.argv[1:] if a != "--simple-fig1"]
SIMPLE_FIG1 = "--simple-fig1" in sys.argv
root, out = Path(args[0]), Path(args[1])
# Optional label added to every figure title, such as the collection noise.
TAG = f" [{args[2]}]" if len(args) > 2 else ""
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
            "rounds": r.get("rounds_used", r["args"].get("rounds", 1)) if r.get("method") == "dagger" else 1,
        }
    )

METHODS = ["bc", "dagger"]
WIDTHS = sorted({k[1] for k in runs}, reverse=True)
BUDGETS = sorted({k[2] for k in runs})


def budgets(width):
    """Budgets with runs of both methods at this width."""
    return [n for n in BUDGETS if runs[("bc", width, n)] and runs[("dagger", width, n)]]


LEVELS = np.round(np.arange(0.30, 0.951, 0.05), 2)
rng = np.random.default_rng(0)


def isotonic(ys):
    """Closest non-decreasing sequence in least squares (pool adjacent violators).

    Unlike a running maximum, a single lucky budget does not lift every larger
    budget: neighbors that go the wrong way are averaged together.
    """
    blocks = []  # [mean, count]
    for y in ys:
        blocks.append([float(y), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, c2 = blocks.pop()
            m1, c1 = blocks.pop()
            blocks.append([(m1 * c1 + m2 * c2) / (c1 + c2), c1 + c2])
    return np.concatenate([[m] * c for m, c in blocks])


def curve(method, width, field="crash_free", resample=False):
    """Mean over seeds at each budget, made non-decreasing by isotonic regression."""
    ys = []
    for n in budgets(width):
        vals = np.array([r[field] for r in runs[(method, width, n)]])
        if resample:
            vals = rng.choice(vals, size=len(vals), replace=True)
        ys.append(vals.mean())
    return isotonic(ys)


def labels_needed(ys, level, bs):
    """Budget at which a non-decreasing curve first reaches `level`, interpolated on log N.

    Returns (value, kind): kind is "ok", "below" (reached at the smallest budget, so
    the true value is at most that), or "never" (not reached at the largest budget).
    """
    logn = np.log(bs)
    if ys[0] >= level:
        return bs[0], "below"
    if ys[-1] < level:
        return bs[-1], "never"
    j = int(np.argmax(ys >= level))
    # Pooled stretches are flat, so step back to the last budget strictly below.
    i = j - 1
    frac = (level - ys[i]) / (ys[j] - ys[i])
    return float(np.exp(logn[j - 1] + frac * (logn[j] - logn[j - 1]))), "ok"


def exchange(width, resample=False):
    """R(p) per level: (value, kind) with kind in ok / lower (BC never got there) / none."""
    bc, dg = curve("bc", width, resample=resample), curve("dagger", width, resample=resample)
    bs = budgets(width)
    res = []
    for p in LEVELS:
        nb, kb = labels_needed(bc, p, bs)
        nd, kd = labels_needed(dg, p, bs)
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
        "budgets": budgets(w),
        "levels": LEVELS.tolist(),
        "R": [v for v, _ in point],
        "kind": [k for _, k in point],
        "R_p10": np.nanpercentile(boots, 10, axis=0).tolist(),
        "R_p90": np.nanpercentile(boots, 90, axis=0).tolist(),
        "bc_curve": curve("bc", w).tolist(),
        "dagger_curve": curve("dagger", w).tolist(),
    }
(out / "exchange_rate.json").write_text(json.dumps(summary, indent=2) + "\n")

METHOD_COLOR = {"bc": "#2a78d6", "dagger": "#eb6834"}
METHOD_NAME = {"bc": "behavior cloning", "dagger": "DAgger"}
# Ordinal blue ramp: lighter for wider (easier) tracks, darker for narrower.
# Spread so neighboring widths stay distinguishable even at the dark end.
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#123f78", "#08203f", "#04122a"]
WIDTH_COLOR = {w: RAMP[i] for i, w in enumerate(WIDTHS)}
plotstyle.setup()


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def label(n):
    return f"{n / 1000:g}k" if n >= 1000 else str(n)


def panels(n, size=None):
    """A grid of up to three panels per row, `size` inches; returns the figure and a flat list of used axes."""
    ncols = min(3, n)
    nrows = -(-n // ncols)
    fig, grid = plt.subplots(nrows, ncols, figsize=size or (plotstyle.WIDTH, 1.4 + 3.0 * nrows),
                             sharey=True, squeeze=False, facecolor=SURFACE, layout="constrained")
    flat = list(grid.flat)
    for ax in flat[n:]:
        ax.axis("off")
    return fig, flat[:n]


def bottom_of_column(axes, i):
    """Whether no panel sits below panel i, so it carries the x label."""
    return i + min(3, len(axes)) >= len(axes)


def budget_axis(ax, bs):
    ax.set_xscale("log")
    # Ticks at every budget, but only round ones (1, 3 x a power of ten) are
    # labeled, so labels don't run together in a half-width panel.
    major = {m * 10**k for m in (1, 3) for k in range(2, 7)}
    ax.set_xticks(bs, [label(n) if n in major else "" for n in bs])
    ax.minorticks_off()
    ax.set_xlabel("expert labels")



def performance_figure(size=None):
    """Figure 1: performance curves."""
    fig, axes = panels(len(WIDTHS), size)
    for ax, w in zip(axes, WIDTHS):
        style(ax)
        ax.axhline(100, color=MUTED, lw=1, ls=(0, (4, 3)))
        for method, shift in (("bc", 0.95), ("dagger", 1.05)):
            c = METHOD_COLOR[method]
            bs = budgets(w)
            means, lo, hi = [], [], []
            for n in bs:
                v = 100 * np.array([r["crash_free"] for r in runs[(method, w, n)]])
                if not SIMPLE_FIG1:
                    ax.scatter([n * shift] * len(v), v, s=22, color=c, alpha=0.4, edgecolor=SURFACE, lw=1, zorder=3)
                means.append(v.mean()); lo.append(v.min()); hi.append(v.max())
            ax.fill_between(bs, lo, hi, color=c, alpha=0.10, lw=0)
            ax.plot(bs, means, color=c, lw=2, zorder=4, label=METHOD_NAME[method])
            # Hollow markers: DAgger used fewer than 10 rounds at this budget.
            few = np.array([not SIMPLE_FIG1 and method == "dagger"
                            and min(r["rounds"] for r in runs[(method, w, n)]) < 10 for n in bs])
            ax.scatter(np.array(bs)[~few], np.array(means)[~few], s=50, color=c, edgecolor=SURFACE, lw=1.5, zorder=5)
            if few.any():
                ax.scatter(np.array(bs)[few], np.array(means)[few], s=50, color=SURFACE, edgecolor=c, lw=1.8, zorder=5,
                           label="DAgger with fewer than 10 rounds (small budget)")
        ax.set_title(f"track width {w:g} m")
        ax.set_ylim(-4, 106)
        budget_axis(ax, budgets(w))
    for i, a in enumerate(axes):
        if not bottom_of_column(axes, i):
            a.set_xlabel("")
    fig.supylabel("crash-free laps on test tracks (%)", fontsize=plotstyle.FONT, color=MUTED)
    h, l = [], []
    for a in axes:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Crash-free rate vs. labels" if SIMPLE_FIG1 else
                 plotstyle.wrap("Crash-free rate vs. labels. Dots: seeds; line: mean; band: seed range." + TAG))
    return fig


fig = performance_figure()
plotstyle.save(fig, out / "fig1_performance.png")
plt.close(fig)
if SIMPLE_FIG1:
    # The same figure in the shape of a link preview image, 1200 x 630 px.
    fig = performance_figure(size=(14, 7.35))
    fig.get_layout_engine().set(rect=(0.012, 0.02, 0.976, 0.96))  # a margin on all sides
    fig.savefig(out / "fig1_performance_wide.png", dpi=1200 / 14, facecolor=SURFACE)
    plt.close(fig)

# Figure 2: exchange rate vs. performance level.
fig, ax = plt.subplots(figsize=(plotstyle.WIDTH, 5.6), facecolor=SURFACE, layout="constrained")
style(ax)
ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
from matplotlib.lines import Line2D

for w in WIDTHS:
    s = summary[w]
    x = 100 * np.array(s["levels"])
    R = np.array(s["R"], dtype=float)
    kind = np.array(s["kind"])
    c = WIDTH_COLOR[w]
    shown = np.isin(kind, ["ok", "upper_d", "lower"]) & np.isfinite(R)
    if not shown.any():
        continue
    # One line per width through every point, whatever its kind; markers say which kind.
    ax.plot(x[shown], R[shown], color=c, lw=1.8, zorder=3)
    ok = kind == "ok"
    if ok.any():
        p10, p90 = np.array(s["R_p10"]), np.array(s["R_p90"])
        ax.fill_between(x[ok], p10[ok], p90[ok], color=c, alpha=0.15, lw=0)
        ax.scatter(x[ok], R[ok], s=40, color=c, edgecolor=SURFACE, lw=1.2, zorder=4)
    # DAgger already cleared the level at the smallest budget, so its true
    # label count is lower and R is at least the value shown.
    early = kind == "upper_d"
    if early.any():
        ax.scatter(x[early], R[early], s=40, color=SURFACE, edgecolor=c, lw=1.6, zorder=4)
    low = kind == "lower"
    if low.any():
        ax.scatter(x[low], R[low], marker="^", s=55, color=c, edgecolor=SURFACE, lw=1, zorder=4)

width_handles = [Line2D([], [], color=WIDTH_COLOR[w], lw=1.8, label=f"width {w:g} m")
                 for w in WIDTHS if any(k != "none" for k in summary[w]["kind"])]
kind_handles = [
    Line2D([], [], ls="", marker="o", ms=6.5, color=MUTED, mec=SURFACE, label="measured"),
    Line2D([], [], ls="", marker="o", ms=6.5, color=SURFACE, mec=MUTED, mew=1.6,
           label="at least: DAgger reached it\nat the smallest budget"),
    Line2D([], [], ls="", marker="^", ms=7.5, color=MUTED, mec=SURFACE, label="at least: BC never reaches it"),
    Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3)), label="R = 1: DAgger no better"),
]
ax.set_yscale("log")
# Plain numbers on the log axis, whatever its range.
ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200]))
ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("performance level: crash-free laps (%)")
ax.set_ylabel("exchange rate R = BC labels / DAgger labels")
ax.legend(handles=width_handles + [Line2D([], [], ls="", label=" ")] + kind_handles, loc="upper left",
          bbox_to_anchor=(1.02, 1), borderaxespad=0, frameon=False)
fig.suptitle(plotstyle.wrap("Labels BC needs per DAgger label to reach the same crash-free rate.\n"
                            "Bands: 10th-90th percentile over seed bootstraps." + TAG))
plotstyle.save(fig, out / "fig2_exchange_rate.png")
plt.close(fig)

# Figure 3: imitation error on own states vs. held-out states.
fig, axes = panels(len(WIDTHS))
for ax, w in zip(axes, WIDTHS):
    style(ax)
    for method in METHODS:
        c = METHOD_COLOR[method]
        bs = budgets(w)
        gm = lambda f: [np.exp(np.mean(np.log([r[f] for r in runs[(method, w, n)]]))) for n in bs]
        ax.plot(bs, gm("learner_mse"), color=c, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.2,
                label=f"{METHOD_NAME[method]}: on its own driving states")
        ax.plot(bs, gm("val_mse"), color=c, lw=1.5, ls=(0, (2, 2)), marker="s", ms=4, mec=SURFACE, mew=1,
                label=f"{METHOD_NAME[method]}: on held-out training states")
    ax.set_yscale("log")
    ax.set_title(f"track width {w:g} m")
    budget_axis(ax, budgets(w))
for i, a in enumerate(axes):
    if not bottom_of_column(axes, i):
        a.set_xlabel("")
fig.supylabel("imitation error (mean squared steering)", fontsize=plotstyle.FONT, color=MUTED)
h, l = axes[-1].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False)
fig.suptitle(plotstyle.wrap("Imitation error, geometric mean over seeds. "
                            "BC's held-out states are expert states; DAgger's mix expert and learner states." + TAG))
plotstyle.save(fig, out / "fig3_imitation_error.png")
plt.close(fig)

# Console table.
print(f"{'method':>7} {'width':>5} " + " ".join(f"{label(n):>6}" for n in BUDGETS) + "   (mean crash-free over seeds)")
for w in WIDTHS:
    for method in METHODS:
        row = [f"{100 * np.mean([r['crash_free'] for r in runs[(method, w, n)]]):5.0f}%" if n in budgets(w) else "     -"
               for n in BUDGETS]
        print(f"{method:>7} {w:>5g} " + " ".join(row))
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
