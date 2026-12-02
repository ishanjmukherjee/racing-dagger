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

Usage:
  uv run python scripts/crash_model.py OUT_PREFIX NOISE=SWEEP_DIR [...] [--figure-budget 10000]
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

T_HI, T_MAX, L = 500, 900, 4.0

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out_prefix", type=Path)
parser.add_argument("sweeps", nargs="+", help="NOISE=SWEEP_DIR")
parser.add_argument("--figure-budget", type=int, default=10000)
args = parser.parse_args()

agg = defaultdict(lambda: {"err": np.zeros(T_MAX), "active": np.zeros(T_MAX), "crashed": np.zeros(T_MAX), "eps": []})
noises = []
for item in args.sweeps:
    noise, root = float(item.split("=", 1)[0]), Path(item.split("=", 1)[1])
    noises.append(noise)
    for npz in root.glob("*/disagreement.npz"):
        m = re.match(r"(bc|dagger)_w([\d.]+)_N(\d+)_seed(\d+)", npz.parent.name)
        d = np.load(npz)
        g = agg[(noise, m[1], float(m[2]), int(m[3]))]
        n = min(T_MAX, len(d["step_active"]))
        g["err"][:n] += d["step_sq_error_sum"][:n]
        g["active"][:n] += d["step_active"][:n]
        diff = np.zeros(T_MAX + 1)
        for c, lap in zip(d["crash_step"][d["crashed"]], d["lap_steps"][d["crashed"]]):
            lo, hi = int(c), min(int(lap), T_MAX)
            if lo < hi:
                diff[lo] += 1
                diff[hi] -= 1
        g["crashed"] += np.cumsum(diff)[:T_MAX]
        g["eps"].append(json.loads((npz.parent / "report.json").read_text())["train"]["val_mse"])

t = np.arange(1, T_MAX + 1)


def curves(g):
    within = g["active"] + g["crashed"]
    F = np.where(within > 0, g["crashed"] / np.maximum(within, 1), 0.0)
    d = np.where(g["active"] > 0, g["err"] / np.maximum(g["active"], 1), 0.0)
    eps = float(np.mean(g["eps"]))
    measured = np.cumsum((1 - F) * d + F * L)
    model = np.cumsum((1 - F) * eps + F * L)
    return F, d, eps, measured, model


def quad_fit(B):
    """Non-negative least-squares a, b in B(T) = a T + b T^2 over T = 1..T_HI.

    Both terms are costs, so neither may be negative; an unconstrained fit
    can trade a negative linear term for a larger quadratic one.
    """
    tt = t[:T_HI].astype(float)
    X = np.stack([tt, tt**2], axis=1)
    (a, b), _ = nnls(X, B[:T_HI])
    return a, b


rows = []
for key, g in sorted(agg.items()):
    noise, method, w, budget = key
    F, d, eps, measured, model = curves(g)
    a, b = quad_fit(measured)
    h = np.polyfit(t[:T_HI], F[:T_HI], 1)[0]
    crash_part = np.cumsum(F * L)[T_HI - 1]
    rows.append({
        "noise": noise, "method": method, "width": w, "budget": budget,
        "epsilon_heldout": eps, "driving_disagreement": float(np.mean(d[:T_HI])),
        "fit_a": a, "fit_b": b, "crash_rate_h": h, "L_h_over_2": L * h / 2,
        "measured_B": measured[T_HI - 1], "model_B": model[T_HI - 1],
        "measured_over_model": measured[T_HI - 1] / model[T_HI - 1],
        "crash_share_of_B": crash_part / measured[T_HI - 1],
    })
args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
with open(args.out_prefix.with_suffix(".csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

widths = sorted({k[2] for k in agg}, reverse=True)
SURFACE, MUTED, GRID = "#fcfcfb", "#52514e", "#e4e3df"
COLOR = {"bc": "#2a78d6", "dagger": "#eb6834"}
NAME = {"bc": "BC", "dagger": "DAgger"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(len(noises), len(widths), figsize=(3.0 * len(widths), 2.9 * len(noises)),
                         sharex=True, sharey=True, squeeze=False, facecolor=SURFACE)
for r, noise in enumerate(noises):
    for c, w in enumerate(widths):
        ax = axes[r, c]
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
            ax.plot(t[:T_HI], a * t[:T_HI] + b * t[:T_HI] ** 2, color=col, lw=1, ls=(0, (1, 2)),
                    label=f"{NAME[method]} fit aT + bT^2")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, T_MAX)
        if r == 0:
            ax.set_title(f"width {w:g} m", fontsize=10)
        if c == 0:
            ax.set_ylabel(f"collection noise {noise:g}")
        if r == len(noises) - 1:
            ax.set_xlabel("step T")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8, frameon=False)
fig.suptitle(f"Disagreement summed to step T with crashed cars charged 4 per step, {args.figure_budget // 1000}k labels.\n"
             "Dashed: the theory's accounting, driving cars at held-out error epsilon and crashed cars at 4, using the "
             f"measured crash curve. Dotted: aT + bT^2 fitted to steps 1-{T_HI}.", fontsize=10)
fig.tight_layout(rect=(0, 0.05, 1, 0.94))
fig.savefig(args.out_prefix.with_suffix(".png"), dpi=140, facecolor=SURFACE)
print(f"wrote {args.out_prefix.with_suffix('.png')} and {args.out_prefix.with_suffix('.csv')}")
