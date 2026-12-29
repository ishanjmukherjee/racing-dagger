"""Model the crash-penalty disagreement curve in the theory's own accounting.

With crashed cars charged the maximum disagreement L = 4 for the rest of
their lap, total disagreement to step T is

    B(T) = sum_{t <= T} [ (1 - F(t)) d(t) + F(t) L ],

where F(t) is the fraction of cars (still within their lap) that have
crashed by step t and d(t) is the mean disagreement of those still driving.

The model replaces d(t) by epsilon, each method's held-out validation error
(for behavior cloning, its error on expert states), and keeps the measured
crash curve F(t):

    B_model(T) = sum_{t <= T} [ (1 - F(t)) epsilon + F(t) L ].

If the measured curve sits on the model, all excess disagreement comes from
crashes; above it, the policy also disagrees more than epsilon while still
on the track.

It also fits B(T) = a T + b T^2 (a, b >= 0) to the measured curve over steps 1..T_HI.
If crashes accumulate at a constant rate h per step, F(t) ~ h t and
B(T) ~ epsilon T + L h T^2 / 2, so a compares with epsilon (or with the
policy's own driving disagreement) and b with L h / 2, where h is the
slope of F(t) fitted over the same steps.

With ``--start-step S``, everything starts after step S: sums run over
steps S+1 onward, the fit is over the steps after S, and cars that crashed
within their first S steps are left out of the crash curve entirely (they
are no longer driving, so they are already out of the driving average).
Cars placed mid-turn with straight wheels disagree heavily for their first
5-15 steps while the rate-limited steering catches up, and some crash; that
is about placement, so S = 20 removes it from both the measured curve and
the model.

With ``--name disagreement_4laps.npz --laps 4`` it reads four-lap
re-evaluations instead: crashed cars are charged until the end of their
fourth lap, and the step windows scale with the number of laps (fit up to
500 x laps steps, plotted to 900 x laps). The shortest test lap is 504
steps, so every car is still within its laps up to step 2000.

Usage:
  uv run python scripts/crash_model.py OUT_PREFIX NOISE_OR_LABEL=SWEEP_DIR [...] [--figure-budget 10000] [--start-step 20]
      [--name disagreement.npz] [--laps 1]
writes OUT_PREFIX.png and OUT_PREFIX.csv.
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import nnls

from racing_dagger import plotstyle
from racing_dagger.plotstyle import GRID, SURFACE
from racing_dagger.runs import run_files

L = 4.0

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out_prefix", type=Path)
parser.add_argument("sweeps", nargs="+", help="NOISE_OR_LABEL=SWEEP_DIR")
parser.add_argument("--figure-budget", type=int, default=10000)
parser.add_argument("--start-step", type=int, default=0)
parser.add_argument("--name", default="disagreement.npz")
parser.add_argument("--laps", type=int, default=1)
args = parser.parse_args()
T_HI, T_MAX = 500 * args.laps, 900 * args.laps
S = args.start_step

agg = defaultdict(lambda: {"err": np.zeros(T_MAX), "active": np.zeros(T_MAX), "crashed": np.zeros(T_MAX), "eps": []})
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
    for npz in run_files(root, args.name):
        m = re.match(r"(bc|dagger)_w([\d.]+)_N(\d+)_seed(\d+)", npz.parent.name)
        d = np.load(npz)
        g = agg[(noise, m[1], float(m[2]), int(m[3]))]
        n = min(T_MAX, len(d["step_active"]))
        g["err"][:n] += d["step_sq_error_sum"][:n]
        g["active"][:n] += d["step_active"][:n]
        diff = np.zeros(T_MAX + 1)
        for c, lap in zip(d["crash_step"][d["crashed"]], d["lap_steps"][d["crashed"]]):
            lo, hi = int(c), min(int(lap) * args.laps, T_MAX)
            if lo <= S:
                continue  # crashed within the first S steps: left out
            if lo < hi:
                diff[lo] += 1
                diff[hi] -= 1
        g["crashed"] += np.cumsum(diff)[:T_MAX]
        g["eps"].append(json.loads((npz.parent / "report.json").read_text())["train"]["val_mse"])

# Steps since the start step: 1, 2, ...; the fit covers steps S+1..T_HI.
t = np.arange(1, T_MAX - S + 1)
H = T_HI - S


def curves(g):
    within = (g["active"] + g["crashed"])[S:]
    F = np.where(within > 0, g["crashed"][S:] / np.maximum(within, 1), 0.0)
    d = np.where(g["active"][S:] > 0, g["err"][S:] / np.maximum(g["active"][S:], 1), 0.0)
    eps = float(np.mean(g["eps"]))
    measured = np.cumsum((1 - F) * d + F * L)
    model = np.cumsum((1 - F) * eps + F * L)
    return F, d, eps, measured, model


def quad_fit(B):
    """Non-negative least-squares a, b in B(T) = a T + b T^2 over the first H steps.

    Both terms are costs, so neither may be negative; an unconstrained fit
    can trade a negative linear term for a larger quadratic one.
    """
    tt = t[:H].astype(float)
    X = np.stack([tt, tt**2], axis=1)
    (a, b), _ = nnls(X, B[:H])
    return a, b


rows = []
for key, g in sorted(agg.items(), key=lambda kv: (noises.index(kv[0][0]), *kv[0][1:])):
    noise, method, w, budget = key
    F, d, eps, measured, model = curves(g)
    a, b = quad_fit(measured)
    h = np.polyfit(t[:H], F[:H], 1)[0]
    crash_part = np.cumsum(F * L)[H - 1]
    rows.append({
        "noise": noise, "method": method, "width": w, "budget": budget,
        "start_step": S, "epsilon_heldout": eps, "driving_disagreement": float(np.mean(d[:H])),
        "fit_a": a, "fit_b": b, "crash_rate_h": h, "L_h_over_2": L * h / 2,
        "measured_B": measured[H - 1], "model_B": model[H - 1],
        "measured_over_model": measured[H - 1] / model[H - 1],
        "crash_share_of_B": crash_part / measured[H - 1],
    })
args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
with open(args.out_prefix.with_suffix(".csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

# Widths every setting has.
widths = sorted(set.intersection(*({k[2] for k in agg if k[0] == n} for n in noises)), reverse=True)
COLOR = {"bc": "#2a78d6", "dagger": "#eb6834"}
NAME = {"bc": "BC", "dagger": "DAgger"}
plotstyle.setup()
# Each setting is a block of panels, one per width, at most three to a row.
ncols = min(3, len(widths))
nrows = -(-len(widths) // ncols)
fig = plt.figure(figsize=(plotstyle.WIDTH, 1.6 + (2.25 * nrows + 0.5) * len(noises)), facecolor=SURFACE,
                 layout="constrained")
blocks = fig.subfigures(len(noises), 1, squeeze=False)[:, 0]
first = None
for noise, block in zip(noises, blocks):
    block.set_facecolor("none")
    block.suptitle(setting_name(noise), fontsize=plotstyle.FONT, fontweight="bold")
    grid = block.subplots(nrows, ncols, squeeze=False)
    for i, ax in enumerate(grid.flat):
        if i >= len(widths):
            ax.axis("off")
            continue
        w = widths[i]
        if first is None:
            first = ax
        else:
            ax.sharex(first)
            ax.sharey(first)
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        for method in ("bc", "dagger"):
            g = agg.get((noise, method, w, args.figure_budget))
            if not g:
                continue
            F, d, eps, measured, model = curves(g)
            a, b = quad_fit(measured)
            col = COLOR[method]
            ax.plot(t, measured, color=col, lw=2, label=f"{NAME[method]} measured")
            ax.plot(t, model, color=col, lw=1.2, ls=(0, (4, 3)), label=f"{NAME[method]} model: eps driving, 4 crashed")
            ax.plot(t[:H], a * t[:H] + b * t[:H] ** 2, color=col, lw=1, ls=(0, (1, 2)),
                    label=f"{NAME[method]} fit aT + bT^2")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, T_MAX - S)
        ax.set_title(f"width {w:g} m")
        # Tick labels and x label only where no panel of the block sits below.
        bottom = i + ncols >= len(widths)
        ax.tick_params(labelbottom=bottom, labelleft=i % ncols == 0)
        if bottom:
            ax.set_xlabel(f"steps since step {S}" if S else "step T")
start = (f"Disagreement added after step {S}; cars that crashed in their first {S} steps left out"
         if S else "Disagreement summed to step T")
fig.suptitle(plotstyle.wrap(
    f"{args.laps}-lap drives. " * (args.laps > 1) + f"{start}; crashed cars charged 4 per step; {args.figure_budget // 1000}k labels.\n"
    "Dashed: the theory's accounting, driving cars at held-out error epsilon and crashed cars at 4, using the "
    f"measured crash curve. Dotted: aT + bT^2 fitted up to step {T_HI}."))
handles, labels = first.get_legend_handles_labels()
plotstyle.legend_below(fig, handles, labels, ncol=2)
plotstyle.save(fig, args.out_prefix.with_suffix(".png"))
plt.close(fig)
print(f"wrote {args.out_prefix.with_suffix('.png')} and {args.out_prefix.with_suffix('.csv')}")
