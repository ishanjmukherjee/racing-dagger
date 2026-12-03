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

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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
    for npz in sorted(root.glob("*/disagreement.npz")):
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

SURFACE, MUTED, GRID = "#fcfcfb", "#52514e", "#e4e3df"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#123f78", "#08203f"]
WIDTH_COLOR = {w: RAMP[i % len(RAMP)] for i, w in enumerate(widths)}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)


fig, axes = plt.subplots(len(noises), len(args.levels), figsize=(3.4 * len(args.levels), 3.6 * len(noises)),
                         sharex=True, sharey=True, squeeze=False, facecolor=SURFACE)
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
            ax.plot(T, np.where(ok | lower | lower_d, R, np.nan), color=col, lw=1.6, label=f"{w:g} m")
            ax.scatter(T[ok], R[ok], color=col, s=16, zorder=3)
            ax.scatter(T[lower], R[lower], color=col, marker="^", facecolor="none", s=26, zorder=3)
            ax.scatter(T[lower_d], R[lower_d], color=col, marker="o", facecolor="none", s=18, zorder=3)
        ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (2, 2)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(HORIZONS, [str(t) for t in HORIZONS])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if r == 0:
            ax.set_title(f"{level:.0%} of cars survive to step T", fontsize=10)
        if c == 0:
            ax.set_ylabel(f"{setting_name(noise, True)}: R (BC / DAgger labels)")
        if r == len(noises) - 1:
            ax.set_xlabel("horizon T (steps of 0.5 m)")
handles, labels_ = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels_, loc="lower center", ncol=len(widths), fontsize=8, frameon=False, title="track width")
fig.suptitle("Exchange rate when policies are scored by survival to step T instead of a full lap.\n"
             "Filled: measured. Open: lower bounds (circles: DAgger reaches the level at its smallest budget;\n"
             "triangles: BC never reaches it). Bands: 10th-90th percentile over resampled seeds.", fontsize=10)
fig.tight_layout(rect=(0, 0.08, 1, 0.90))
fig.savefig(args.out_prefix.with_suffix(".png"), dpi=140, facecolor=SURFACE)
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
    fig, axes = plt.subplots(len(noises), len(widths), figsize=(3.0 * len(widths), 2.8 * len(noises)),
                             sharex=True, sharey=True, squeeze=False, facecolor=SURFACE)
    for r, noise in enumerate(noises):
        for c, w in enumerate(widths):
            ax = axes[r, c]
            style(ax)
            for method, ls in (("bc", "-"), ("dagger", "--")):
                sel = [x for x in lap_rows if x["noise"] == noise and x["method"] == method and x["width"] == w]
                for k, lw in ((1, 1.0), (4, 2.0)):
                    ax.plot([x["budget"] for x in sel], [x[f"crash_free_{k}_laps"] for x in sel],
                            color=COLOR[method], ls=ls, lw=lw,
                            label=f"{'BC' if method == 'bc' else 'DAgger'}, {k} lap{'s' if k > 1 else ''}")
            ax.set_xscale("log")
            if r == 0:
                ax.set_title(f"width {w:g} m", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{setting_name(noise, True)}: crash-free")
            if r == len(noises) - 1:
                ax.set_xlabel("labels")
    handles, labels_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=4, fontsize=8, frameon=False)
    n_seeds = sorted({x["seeds"] for x in lap_rows})
    seeds = f"{n_seeds[0]}" if len(n_seeds) == 1 else f"{n_seeds[0]}-{n_seeds[-1]}"
    fig.suptitle(f"Crash-free after one lap (thin) and four laps (thick), {seeds} seeds per point, noise-free evaluation.\n"
                 "Each lap retraces the same track, so the gap is how often a car that finished a lap fails to "
                 "repeat it.", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(out.with_suffix(".png"), dpi=140, facecolor=SURFACE)
    print(f"wrote {out.with_suffix('.png')} and {out.with_suffix('.csv')}")
