"""Does BC's crash risk compound over the lap (T^2 eps) while DAgger's stays flat (T eps)?

The standard bounds say a policy imitating the expert with per-step error eps
fails within T steps with probability up to about T eps for DAgger, whose
training states come from its own driving, but T^2 eps for behavior cloning,
whose mistakes take it to states it never trained on, where it makes more
mistakes. The two predict different shapes for the fraction of cars crashed
by step t of an evaluation drive: growing like t (slope 1 on log-log axes)
for DAgger and like t^2 (slope 2) for behavior cloning, while the fraction is
still small.

Every evaluation saved each car's crash step, or the step it finished its lap
on, which depends on the track's length. This script pools the cars of all
seeds and budgets for each method and width, estimates the fraction crashed
by step t with the Kaplan-Meier estimator (a car that finished its lap stops
counting from then on), and fits the log-log slope where the fraction is
between 0.5% and 50%.

The printed table adds each group's mean held-out validation error (on
expert states for behavior cloning, on the aggregated data for DAgger). One
step is 0.05 s, 0.5 m of driving.

Pooling seeds and budgets mixes policies with very different crash rates, so
a curve that rises steeply and then flattens can reflect weak policies
crashing early and strong ones surviving, not a hazard that falls over time
for any one policy. The fitted slope averages over the whole 0.5%-50% range
and is only a summary of shape.

Usage: uv run python scripts/crash_timing.py OUT.png NAME=SWEEP_DIR [NAME=SWEEP_DIR ...]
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
from racing_dagger.runs import run_files

out = Path(sys.argv[1])
sweeps = [(a.split("=", 1)[0], Path(a.split("=", 1)[1])) for a in sys.argv[2:]]
T_MAX = 900
LOW, HIGH = 0.005, 0.5


def load(root):
    """Per (method, width): crash steps, censoring steps, and mean validation error."""
    cars = defaultdict(lambda: {"event": [], "time": [], "eps": []})
    for npz in run_files(root, "eval_cars.npz"):
        m = re.match(r"(bc|dagger)_w([\d.]+)_N(\d+)_seed(\d+)", npz.parent.name)
        d = np.load(npz)
        g = cars[(m[1], float(m[2]))]
        g["event"].append(d["crashed"])
        g["time"].append(np.where(d["crashed"], d["crash_step"], d["steps"]))
        g["eps"].append(json.loads((npz.parent / "report.json").read_text())["train"]["val_mse"])
    return {k: (np.concatenate(v["event"]), np.concatenate(v["time"]), float(np.mean(v["eps"]))) for k, v in cars.items()}


def kaplan_meier(event, time):
    """Fraction crashed by each step 1..T_MAX, with finished cars censored."""
    crashed = np.bincount(time[event], minlength=T_MAX + 2)[1 : T_MAX + 1]
    leaving = np.bincount(time, minlength=T_MAX + 2)[1 : T_MAX + 1]
    at_risk = len(time) - np.concatenate([[0], np.cumsum(leaving)[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        survive = np.cumprod(np.where(at_risk > 0, 1 - crashed / np.maximum(at_risk, 1), 1.0))
    return 1 - survive


def slope(F):
    t = np.arange(1, T_MAX + 1)
    keep = (F > LOW) & (F < HIGH)
    if keep.sum() < 10:
        return np.nan
    return np.polyfit(np.log(t[keep]), np.log(F[keep]), 1)[0]


data = {name: load(root) for name, root in sweeps}
widths = sorted({k[1] for d in data.values() for k in d}, reverse=True)

COLOR = {"bc": "#2a78d6", "dagger": "#eb6834"}
NAME = {"bc": "behavior cloning", "dagger": "DAgger"}
plotstyle.setup()
t = np.arange(1, T_MAX + 1)
# Three widths a row; each sweep takes as many rows as its widths need, one under the other.
NCOLS = 3
per_sweep = -(-len(widths) // NCOLS)
fig, axes = plt.subplots(per_sweep * len(sweeps), NCOLS, figsize=(plotstyle.WIDTH, 2.7 * per_sweep * len(sweeps) + 1.8),
                         sharex=True, sharey=True, squeeze=False, facecolor=SURFACE, layout="constrained")
for ax in axes.flat:
    ax.axis("off")
rows = []
for c_sweep, (name, _) in enumerate(sweeps):
    for i, w in enumerate(widths):
        r, c = c_sweep * per_sweep + i // NCOLS, i % NCOLS
        ax = axes[r, c]
        ax.axis("on")
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8, which="both")
        ax.spines[["top", "right"]].set_visible(False)
        notes = []
        for method in ("bc", "dagger"):
            if (method, w) not in data[name]:
                continue
            event, time, eps = data[name][(method, w)]
            F = kaplan_meier(event, time)
            k = slope(F)
            rows.append((name, w, method, k, F[399], F[-1], eps, len(event)))
            shown = F > 0
            ax.plot(t[shown], F[shown], color=COLOR[method], lw=1.8)
            short = "BC" if method == "bc" else "DAgger"
            notes.append(f"{short} {k:.2f}" if np.isfinite(k) else f"{short} too few crashes")
        # Reference slopes 1 and 2 through a common point.
        for p, ls in ((1, (0, (4, 3))), (2, (0, (1, 2)))):
            ax.plot(t, 0.002 * (t / 20) ** p, color=MUTED, lw=1, ls=ls)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(5e-4, 1.2)
        ax.set_xlim(5, T_MAX)
        # The fitted slopes go above the panel, where they cover no curve.
        slopes = "slopes: " + ", ".join(notes)
        ax.set_title(f"width {w:g} m\n{slopes}", fontsize=plotstyle.SMALL)
        if c == 0:
            ax.set_ylabel(name, fontsize=plotstyle.FONT)
fig.supxlabel("step t of the lap (0.5 m each)", fontsize=plotstyle.FONT, color=MUTED)
fig.supylabel("fraction crashed by step t; rows: sweep", fontsize=plotstyle.FONT, color=MUTED)
fig.suptitle(plotstyle.wrap("When cars crash: fraction crashed by each step, all seeds and budgets pooled "
                            f"(Kaplan-Meier). Slopes fit where the fraction is {LOW:.1%}-{HIGH:.0%}."))
plotstyle.legend_below(fig, handles=[
    plt.Line2D([], [], color=COLOR["bc"], lw=1.8, label=NAME["bc"]),
    plt.Line2D([], [], color=COLOR["dagger"], lw=1.8, label=NAME["dagger"]),
    plt.Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3)), label="slope 1: grows like t (DAgger bound)"),
    plt.Line2D([], [], color=MUTED, lw=1, ls=(0, (1, 2)), label="slope 2: grows like t^2 (BC bound)")], ncol=2)
plotstyle.save(fig, out)

print(f"{'sweep':>12} {'width':>5} {'method':>7} | {'slope':>5} | {'crashed by step 400':>19} | {'by 900':>6} | "
      f"{'val mse':>9} | cars")
for name, w, method, k, f400, f900, eps, n in rows:
    print(f"{name:>12} {w:>5g} {method:>7} | {k:5.2f} | {f400:19.1%} | {f900:6.1%} | {eps:9.2e} | {n}")
print(f"wrote {out}")
