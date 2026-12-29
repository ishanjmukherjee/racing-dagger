"""Exchange rate against collection noise, from per-noise sweep analyses.

Reads ``exchange_rate.json`` from one analysis directory per noise level and
plots, for each of a few performance levels, the exchange rate R against the
steering noise used while collecting data, one line per track width. Lower
bounds (BC never reached the level, or DAgger reached it at the smallest
budget) are drawn as open markers.

A companion figure (OUT with ``_performance`` added) plots each method's
mean crash-free rate at small budgets against noise, from the sweep
directory that holds each analysis directory. Where both methods already
clear a level at the smallest budget no exchange rate exists, and this
figure shows what noise does there.

Another figure (OUT with ``_reach`` added) plots R against how far the
expert's own data reaches from the centerline at that noise: the 95th
percentile of the sideways
offset in the expert's labeled states, as a fraction of the distance from
centerline to edge. The same noise moves the car much further, relative to
the track, on a narrow track than on a wide one, so this lines up widths by
how far their data actually reaches. It is measured here by letting the
expert drive collection rollouts at each noise level and width.

Usage:
  uv run python scripts/noise_summary.py OUT.png HORIZON NOISE=ANALYSIS_DIR [NOISE=ANALYSIS_DIR ...]
for example
  uv run python scripts/noise_summary.py outputs/noise_summary.png 200 \\
      0=outputs/sweep_h200/analysis 0.2=outputs/sweep_h200_noise0.2/analysis ...
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
import numpy as np
import torch

from racing_dagger import plotstyle
from racing_dagger.car import CarConfig
from racing_dagger.plotstyle import GRID, MUTED, SURFACE
from racing_dagger.rollout import RacingEnv, _where, sample_starts
from racing_dagger.runs import load_reports

LEVELS = (0.8, 0.85, 0.9, 0.95)
# Noise levels span 0.0005 to 0.7 plus 0, so noise axes are linear below
# LINTHRESH and logarithmic above it.
LINTHRESH = 0.0005
# Budgets for the companion figure of crash-free rate against noise.
SMALL_BUDGETS = (1000, 3000)


def expert_reach(width: float, noise: float, horizon: int, n_cars: int = 2000) -> float:
    """95th percentile of |offset| / half-width over the expert's labeled states."""
    tracks = Path("data/tracks" if width == 8 else f"data/tracks_w{width:g}") / "train.npz"
    env = RacingEnv.from_split(tracks, car=CarConfig(steer_noise=noise))
    g = torch.Generator().manual_seed(0)
    state = env.reset(*sample_starts(env, n_cars, generator=g), generator=g)
    active = torch.ones(n_cars, dtype=torch.bool)
    offsets = []
    for _ in range(horizon):
        offsets.append(state.where.lateral.abs()[active])
        state = _where(active, env.step(state, env.expert_action(state), g), state)
        active &= ~state.where.off_track
    return (torch.cat(offsets) / (width / 2)).quantile(0.95).item()


def noise_axis(ax):
    ax.set_xscale("symlog", linthresh=LINTHRESH, linscale=0.5)
    ax.set_xlim(-LINTHRESH / 4, max(noises) * 1.25)
    ax.set_xticks([0, 1e-3, 1e-2, 1e-1], ["0", "0.001", "0.01", "0.1"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


out, horizon = Path(sys.argv[1]), int(sys.argv[2])
sweeps = {float(a.split("=")[0]): json.loads((Path(a.split("=")[1]) / "exchange_rate.json").read_text())
          for a in sys.argv[3:]}
noises = sorted(sweeps)
widths = sorted({float(w) for s in sweeps.values() for w in s}, reverse=True)
reach = {(w, n): expert_reach(w, n, horizon) for w in widths for n in noises}

RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b", "#0a2a52"]
color = {w: RAMP[i] for i, w in enumerate(widths)}
NCOLS = 3
plotstyle.setup()
rows = []
for xkind in ("noise", "reach"):
    fig, axes = plt.subplots(2, 2, figsize=(plotstyle.WIDTH, 7.6), sharex=True, sharey=True, facecolor=SURFACE,
                             layout="constrained")
    axes = axes.ravel()
    for col, level in enumerate(LEVELS):
        ax = axes[col]
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
        for w in widths:
            xs, ys, kinds = [], [], []
            for n in noises:
                s = sweeps[n].get(f"{w:g}") or sweeps[n].get(str(w))
                i = s["levels"].index(round(level, 2))
                R, kind = s["R"][i], s["kind"][i]
                if kind == "none" or R is None or np.isnan(R):
                    continue
                xs.append(n if xkind == "noise" else reach[(w, n)])
                ys.append(R)
                kinds.append(kind)
                if xkind == "noise":
                    rows.append((level, w, n, R, kind))
            xs, ys, kinds = np.array(xs), np.array(ys), np.array(kinds)
            if not len(xs):
                continue
            ax.plot(xs, ys, color=color[w], lw=2, alpha=0.9, label=f"width {w:g} m")
            exact = kinds == "ok"
            ax.scatter(xs[exact], ys[exact], s=44, color=color[w], edgecolor=SURFACE, lw=1, zorder=4)
            ax.scatter(xs[~exact], ys[~exact], s=44, color=SURFACE, edgecolor=color[w], lw=1.8, zorder=4)
        ax.set_yscale("log")
        ax.set_title(f"R at {int(level * 100)}% crash-free")
        if xkind == "noise":
            noise_axis(ax)
    fig.supxlabel("steering noise while collecting (std, fraction of full lock; symlog)" if xkind == "noise"
                  else "expert data's reach: 95th pct sideways offset / half-width", fontsize=plotstyle.FONT,
                  color=MUTED)
    fig.supylabel("exchange rate R = BC labels / DAgger labels", fontsize=plotstyle.FONT, color=MUTED)
    handles, _ = axes[-1].get_legend_handles_labels()
    handles += [Line2D([], [], ls="", marker="o", ms=7, color=MUTED, mec=SURFACE, label="measured"),
                Line2D([], [], ls="", marker="o", ms=7, mfc=SURFACE, mec=MUTED, mew=1.8,
                       label="lower bound: BC never reaches\nthe level, or DAgger reaches it\nat its smallest budget")]
    what = "collection noise" if xkind == "noise" else "how far the expert's data reaches from the centerline"
    title = f"Exchange rate vs. {what} ({horizon}-step rollouts; evaluation noise-free)"
    fig.suptitle(title if len(title) <= 88 else title.replace(" (", "\n(", 1))
    plotstyle.legend_below(fig, handles=handles, ncol=4)
    plotstyle.save(fig, out if xkind == "noise" else out.with_name(out.stem + "_reach.png"))
    plt.close(fig)

# Companion figure: mean crash-free rate at small budgets against noise.
sweep_reports = {float(a.split("=")[0]): load_reports(Path(a.split("=")[1]).parent) for a in sys.argv[3:]}


def mean_crash_free(method, w, budget, n):
    vals = [r["eval"]["crash_free"] for name, r in sweep_reports[n].items()
            if name.startswith(f"{method}_w{w:g}_N{budget}_seed")]
    return 100 * np.mean(vals) if vals else np.nan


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


METHOD_COLOR = {"bc": "#2a78d6", "dagger": "#eb6834"}
fig, subfigs, groups = group_panels(len(SMALL_BUDGETS), len(widths))
perf = {}
for r, budget in enumerate(SMALL_BUDGETS):
    subfigs[r].supylabel(f"crash-free at {budget // 1000}k labels (%)", fontsize=plotstyle.FONT, color=MUTED)
    subfigs[r].suptitle(f"{budget // 1000}k labels", fontsize=plotstyle.FONT)
    for c, w in enumerate(widths):
        ax = groups[r][c]
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(100, color=MUTED, lw=1, ls=(0, (4, 3)))
        for method, name in (("bc", "behavior cloning"), ("dagger", "DAgger")):
            ys = [mean_crash_free(method, w, budget, n) for n in noises]
            perf[(method, w, budget)] = ys
            ax.plot(noises, ys, color=METHOD_COLOR[method], lw=2, marker="o", ms=5, mec=SURFACE, label=name)
        ax.set_ylim(-4, 106)
        noise_axis(ax)
        ax.set_title(f"width {w:g} m")
subfigs[-1].supxlabel("collection noise (symlog)", fontsize=plotstyle.FONT, color=MUTED)
fig.suptitle(f"Mean crash-free rate at small budgets vs. collection noise\n({horizon}-step rollouts; "
             "evaluation noise-free)")
plotstyle.legend_below(fig, *groups[0][0].get_legend_handles_labels(), ncol=2)
perf_out = out.with_name(out.stem + "_performance" + out.suffix)
plotstyle.save(fig, perf_out)

print(f"{'level':>5} {'width':>5} | " + " ".join(f"{n:>7g}" for n in noises))
for level in LEVELS:
    for w in widths:
        cells = []
        for n in noises:
            hit = [r for r in rows if r[0] == level and r[1] == w and r[2] == n]
            cells.append("      -" if not hit else f"{'>=' if hit[0][4] != 'ok' else '  '}{hit[0][3]:5.1f}")
        print(f"{int(level * 100):>4}% {w:>5g} | " + " ".join(cells))
print("\nexpert reach (95th pct offset / half-width):")
for w in widths:
    print(f"  width {w:g} m: " + ", ".join(f"{n:g}: {reach[(w, n)]:.2f}" for n in noises))
print("\nmean crash-free at small budgets (BC / DAgger):")
for budget in SMALL_BUDGETS:
    for w in widths:
        cells = [f"{b:3.0f}/{d:3.0f}" for b, d in zip(perf[("bc", w, budget)], perf[("dagger", w, budget)])]
        print(f"  {budget // 1000}k, width {w:g} m: " + "  ".join(f"{n:g}: {c}" for n, c in zip(noises, cells)))
print(f"wrote {out} and {perf_out}")
