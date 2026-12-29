"""Exchange rate as a function of how long the learner has to drive.

The bounds charge behavior cloning up to T^2 epsilon over a T-step drive and
DAgger T epsilon, so the labels DAgger saves should grow with T. This scores
every policy by the fraction of cars still on the track after T steps
(survival to step T), from the one-lap ``disagreement.npz`` files of
scripts/reeval_disagreement.py, and computes the exchange rate R at each T
exactly as scripts/analyze_sweep.py does for full laps: seed means made
non-decreasing in budget by isotonic regression, labels interpolated on log
budget, 10th-90th percentile bands from resampling seeds. Every test lap is
at least 500 steps long, so up to T = 500 every car is still within its lap.

If ``disagreement_4laps.npz`` files (``--laps 4``) are present, a second
figure shows crash-free rates after 1-4 laps. Evaluation is noise-free and
each lap retraces the same track, so later laps test whether a car that
survived one lap repeats it, not a longer horizon on new road.

Usage:
  uv run python scripts/horizon_exchange.py OUT_PREFIX NOISE_OR_LABEL=SWEEP_DIR [...] [--levels 0.8 0.9 0.95]
writes OUT_PREFIX.png, OUT_PREFIX.csv and, with four-lap files, OUT_PREFIX_laps.png and OUT_PREFIX_laps.csv.
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.ticker
from matplotlib.lines import Line2D

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from racing_dagger import plotstyle
from racing_dagger.plotstyle import GRID, MUTED, SURFACE
from racing_dagger.runs import run_files

HORIZONS = [50, 100, 200, 300, 400, 500]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out_prefix", type=Path)
parser.add_argument("sweeps", nargs="+", help="NOISE_OR_LABEL=SWEEP_DIR")
parser.add_argument("--levels", type=float, nargs="+", default=[0.8, 0.9, 0.95])
parser.add_argument("--boot", type=int, default=500)
args = parser.parse_args()

# surv[(noise, method, width, budget)] -> list over seeds of survival at each horizon
surv = defaultdict(list)
laps = defaultdict(list)
def setting(text):
    """A sweep's label: its collection noise as a number, or any other text."""
    try:
        return float(text)
    except ValueError:
        return text


def setting_name(s, short=False):
    if isinstance(s, float):
        return f"noise {s:g}" if short else f"collection noise {s:g}"
    return s


noises = []
for item in args.sweeps:
    noise, root = setting(item.split("=", 1)[0]), Path(item.split("=", 1)[1])
    noises.append(noise)
    for npz in run_files(root, "disagreement.npz"):
        m = re.match(r"(bc|dagger)_w([\d.]+)_N(\d+)_seed(\d+)", npz.parent.name)
        key = (noise, m[1], float(m[2]), int(m[3]))
        d = np.load(npz)
        crash = np.where(d["crashed"], d["crash_step"], np.iinfo(np.int64).max)
        surv[key].append([float(np.mean(crash >= T)) for T in HORIZONS])
        four = npz.parent / "disagreement_4laps.npz"
        if four.exists():
            d4 = np.load(four)
            c4 = np.where(d4["crashed"], d4["crash_step"], np.iinfo(np.int64).max)
            laps[key].append([float(np.mean(c4 >= k * d4["lap_steps"])) for k in (1, 2, 3, 4)])
surv = {k: np.array(v) for k, v in surv.items()}
# Widths every setting has.
widths = sorted(set.intersection(*({k[2] for k in surv if k[0] == n} for n in noises)), reverse=True)
rng = np.random.default_rng(0)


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


def labels_needed(ys, level, bs):
    """Budget where a non-decreasing curve first reaches `level` (log interpolation), and its kind."""
    if ys[0] >= level:
        return bs[0], "below"
    if ys[-1] < level:
        return bs[-1], "never"
    j = int(np.argmax(ys >= level))
    frac = (level - ys[j - 1]) / (ys[j] - ys[j - 1])
    return float(np.exp(np.log(bs[j - 1]) + frac * (np.log(bs[j]) - np.log(bs[j - 1])))), "ok"


def budgets(noise, w):
    both = {k[3] for k in surv if k[:3] == (noise, "bc", w)} & {k[3] for k in surv if k[:3] == (noise, "dagger", w)}
    return sorted(both)


def exchange(noise, w, h, level, resample=False):
    bs = budgets(noise, w)
    curves = {}
    for method in ("bc", "dagger"):
        ys = []
        for b in bs:
            v = surv[(noise, method, w, b)][:, h]
            if resample:
                v = rng.choice(v, size=len(v), replace=True)
            ys.append(v.mean())
        curves[method] = isotonic(ys)
    nb, kb = labels_needed(curves["bc"], level, bs)
    nd, kd = labels_needed(curves["dagger"], level, bs)
    if kd == "never" or (kd == "below" and kb == "below"):
        return np.nan, "none"
    if kb == "never":
        return nb / nd, "lower"
    return nb / nd, "ok" if kd == "ok" else "lower_dagger"  # DAgger needs at most the smallest budget


rows = []
for noise in noises:
    for w in widths:
        for level in args.levels:
            for h, T in enumerate(HORIZONS):
                r, kind = exchange(noise, w, h, level)
                boots = [exchange(noise, w, h, level, resample=True)[0] for _ in range(args.boot)]
                rows.append({"noise": noise, "width": w, "level": level, "T": T, "R": r, "kind": kind,
                             "R_p10": np.nanpercentile(boots, 10) if np.isfinite(boots).any() else np.nan,
                             "R_p90": np.nanpercentile(boots, 90) if np.isfinite(boots).any() else np.nan})
args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
with open(args.out_prefix.with_suffix(".csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#123f78", "#08203f"]
WIDTH_COLOR = {w: RAMP[i % len(RAMP)] for i, w in enumerate(widths)}
NCOLS = 3
plotstyle.setup()


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)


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


fig, axes = plt.subplots(len(noises), len(args.levels), figsize=(plotstyle.WIDTH, 1.8 + 3.0 * len(noises)),
                         sharex=True, sharey=True, squeeze=False, facecolor=SURFACE, layout="constrained")
for r, noise in enumerate(noises):
    for c, level in enumerate(args.levels):
        ax = axes[r, c]
        style(ax)
        for w in widths:
            sel = [x for x in rows if x["noise"] == noise and x["width"] == w and x["level"] == level]
            T = np.array([x["T"] for x in sel])
            R = np.array([x["R"] for x in sel])
            ok = np.array([x["kind"] == "ok" for x in sel])
            lower = np.array([x["kind"] == "lower" for x in sel])
            lower_d = np.array([x["kind"] == "lower_dagger" for x in sel])
            col = WIDTH_COLOR[w]
            ax.fill_between(T, [x["R_p10"] for x in sel], [x["R_p90"] for x in sel], color=col, alpha=0.12, lw=0)
            ax.plot(T, np.where(ok | lower | lower_d, R, np.nan), color=col, lw=2, label=f"{w:g} m")
            ax.scatter(T[ok], R[ok], color=col, s=30, zorder=3)
            ax.scatter(T[lower], R[lower], color=col, marker="^", facecolor="none", s=48, lw=1.4, zorder=3)
            ax.scatter(T[lower_d], R[lower_d], color=col, marker="o", facecolor="none", s=34, lw=1.4, zorder=3)
        ax.axhline(1, color=MUTED, lw=1, ls=(0, (2, 2)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        # Ticks at every horizon; 400 is left unlabeled so 300, 400 and 500 don't run together.
        ax.set_xticks(HORIZONS, [str(t) if t != 400 else "" for t in HORIZONS])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if r == 0:
            ax.set_title(f"{level:.0%} of cars survive\nto step T")
        if c == 0:
            ax.set_ylabel(f"{setting_name(noise, True)}\nR (BC / DAgger labels)")
fig.supxlabel("horizon T (steps of 0.5 m)", fontsize=plotstyle.FONT, color=MUTED)
fig.suptitle("Exchange rate when policies are scored by survival to step T instead of a full lap.\n"
             "Bands: 10th-90th percentile over resampled seeds.")
handles, labels_ = axes[0, 0].get_legend_handles_labels()
plotstyle.legend_below(fig, handles, labels_, ncol=len(widths), title="track width")
kind_handles = [
    Line2D([], [], ls="", marker="o", ms=6, color=MUTED, label="filled: measured"),
    Line2D([], [], ls="", marker="o", ms=6.5, mfc="none", mec=MUTED, mew=1.4,
           label="open: lower bound, DAgger reaches\nthe level at its smallest budget"),
    Line2D([], [], ls="", marker="^", ms=7.5, mfc="none", mec=MUTED, mew=1.4,
           label="open: lower bound,\nBC never reaches it"),
]
plotstyle.legend_below(fig, handles=kind_handles, ncol=3, gap=0.02)
plotstyle.save(fig, args.out_prefix.with_suffix(".png"))
print(f"wrote {args.out_prefix.with_suffix('.png')} and {args.out_prefix.with_suffix('.csv')}")

if laps:
    lap_rows = []
    for key, v in sorted(laps.items(), key=lambda kv: (noises.index(kv[0][0]), *kv[0][1:])):
        v = np.array(v)
        noise, method, w, b = key
        lap_rows.append({"noise": noise, "method": method, "width": w, "budget": b, "seeds": len(v),
                         **{f"crash_free_{k}_laps": float(v[:, k - 1].mean()) for k in (1, 2, 3, 4)}})
    out = args.out_prefix.with_name(args.out_prefix.name + "_laps")
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lap_rows[0]))
        writer.writeheader()
        writer.writerows(lap_rows)
    COLOR = {"bc": "#2a78d6", "dagger": "#eb6834"}
    fig, subfigs, groups = group_panels(len(noises), len(widths))
    for r, noise in enumerate(noises):
        subfigs[r].suptitle(setting_name(noise, True), fontsize=plotstyle.FONT)
        subfigs[r].supylabel("crash-free", fontsize=plotstyle.FONT, color=MUTED)
        for c, w in enumerate(widths):
            ax = groups[r][c]
            style(ax)
            for method, ls in (("bc", "-"), ("dagger", "--")):
                sel = [x for x in lap_rows if x["noise"] == noise and x["method"] == method and x["width"] == w]
                for k, lw in ((1, 1.2), (4, 2.6)):
                    ax.plot([x["budget"] for x in sel], [x[f"crash_free_{k}_laps"] for x in sel],
                            color=COLOR[method], ls=ls, lw=lw,
                            label=f"{'BC' if method == 'bc' else 'DAgger'}, {k} lap{'s' if k > 1 else ''}")
            ax.set_xscale("log")
            ax.set_title(f"width {w:g} m")
    same_limits(groups)
    subfigs[-1].supxlabel("labels", fontsize=plotstyle.FONT, color=MUTED)
    for g in groups:
        g[0].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.2))
    handles, labels_ = groups[0][0].get_legend_handles_labels()
    n_seeds = sorted({x["seeds"] for x in lap_rows})
    seeds = f"{n_seeds[0]}" if len(n_seeds) == 1 else f"{n_seeds[0]}-{n_seeds[-1]}"
    fig.suptitle(plotstyle.wrap(f"Crash-free after one lap (thin) and four laps (thick), {seeds} seeds per point, "
                                "noise-free evaluation. Each lap retraces the same track, so the gap is how often a "
                                "car that finished a lap fails to repeat it.", 88))
    plotstyle.legend_below(fig, handles, labels_, ncol=4)
    plotstyle.save(fig, out.with_suffix(".png"))
    print(f"wrote {out.with_suffix('.png')} and {out.with_suffix('.csv')}")
