"""Does total disagreement grow like T (DAgger) or T^2 (behavior cloning)? And what is epsilon?

The bounds limit a learner's total disagreement with the expert over its own
T-step drive by about T epsilon for DAgger and T^2 epsilon for behavior
cloning, where epsilon is its per-step disagreement on the states it trained
on. For behavior cloning those are expert states, so epsilon is exactly its
held-out validation error and can be measured on its own; for DAgger the
validation set mixes expert and learner states.

From the per-step disagreement files, for each collection noise, width,
method and budget (seeds pooled), this computes B(T), the disagreement summed
over steps 1..T, in two versions: averaged over cars still driving, and with
crashed cars charged the maximum disagreement (4) for the rest of their lap.
Cars start with their wheels straight and steering is rate-limited, so a car
placed in the middle of a tight turn cannot follow the expert for its first
few steps. A handful of such starts produce a burst of disagreement at steps
5-15 for both methods (for well-trained policies at noise 0.2, five of 500
starts carried 78% of all disagreement), which is about placement, not
compounding error. So the fit uses what is added after step T0 = 20:
Delta B(T) = B(T) - B(T0) = c (T - T0)^k, by least squares on log-log axes
for T in T0+5..T_HI, where every car is still within its lap (the shortest
test lap is about 500 steps). k near 1 is linear growth, k near 2
quadratic.

It also reports epsilon (mean held-out validation error over seeds), the
learner's mean per-step disagreement on its own states (B(T_HI) / T_HI), and
their ratio. The figure shows, for one budget, measured B(T) on log-log axes
against the theory's two shapes built from the measured epsilon: T epsilon and
T^2 epsilon.

With ``--name disagreement_4laps.npz --laps 4`` it reads four-lap
re-evaluations instead: crashed cars are charged until the end of their
fourth lap, and the step windows scale with the number of laps (fit up to
500 x laps steps, plotted to 900 x laps). The shortest test lap is 504
steps, so every car is still within its laps up to step 2000.

Usage:
  uv run python scripts/disagreement_scaling.py OUT_PREFIX NOISE_OR_LABEL=SWEEP_DIR [...] [--figure-budget 10000]
      [--name disagreement.npz] [--laps 1]
writes OUT_PREFIX.png, OUT_PREFIX_crash_penalty.png and OUT_PREFIX.csv.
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

T0 = 20
MAX_DISAGREEMENT = 4.0

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out_prefix", type=Path)
parser.add_argument("sweeps", nargs="+", help="NOISE_OR_LABEL=SWEEP_DIR")
parser.add_argument("--figure-budget", type=int, default=10000)
parser.add_argument("--name", default="disagreement.npz")
parser.add_argument("--laps", type=int, default=1)
args = parser.parse_args()
T_HI, T_MAX = 500 * args.laps, 900 * args.laps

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
    for npz in root.glob(f"*/{args.name}"):
        m = re.match(r"(bc|dagger)_w([\d.]+)_N(\d+)_seed(\d+)", npz.parent.name)
        d = np.load(npz)
        g = agg[(noise, m[1], float(m[2]), int(m[3]))]
        n = min(T_MAX, len(d["step_active"]))
        g["err"][:n] += d["step_sq_error_sum"][:n]
        g["active"][:n] += d["step_active"][:n]
        diff = np.zeros(T_MAX + 1)
        for c, lap in zip(d["crash_step"][d["crashed"]], d["lap_steps"][d["crashed"]]):
            lo, hi = int(c), min(int(lap) * args.laps, T_MAX)
            if lo < hi:
                diff[lo] += 1
                diff[hi] -= 1
        g["crashed"] += np.cumsum(diff)[:T_MAX]
        g["eps"].append(json.loads((npz.parent / "report.json").read_text())["train"]["val_mse"])


def cumulative(g, penalty):
    num = g["err"] + (MAX_DISAGREEMENT * g["crashed"] if penalty else 0)
    den = g["active"] + (g["crashed"] if penalty else 0)
    return np.cumsum(np.where(den > 0, num / np.maximum(den, 1), 0.0))


def after_t0(B):
    """Disagreement added after step T0, indexed by steps since T0 (1, 2, ...)."""
    return B[T0:] - B[T0 - 1]


def fit(B):
    dB = after_t0(B)
    u = np.arange(1, len(dB) + 1)
    keep = (u >= 5) & (u <= T_HI - T0) & (dB > 0)
    k, logc = np.polyfit(np.log(u[keep]), np.log(dB[keep]), 1)
    return k, np.exp(logc)


rows = []
for (noise, method, w, b), g in sorted(agg.items(), key=lambda kv: (noises.index(kv[0][0]), *kv[0][1:])):
    eps = float(np.mean(g["eps"]))
    for penalty in (False, True):
        B = cumulative(g, penalty)
        k, c = fit(B)
        rows.append({
            "noise": noise, "method": method, "width": w, "budget": b,
            "version": "crash_penalty" if penalty else "drivers_only",
            "exponent_k": round(k, 3), "coefficient_c": c,
            "epsilon_heldout": eps, "own_state_per_step": after_t0(B)[T_HI - T0 - 1] / (T_HI - T0),
            "own_over_epsilon": after_t0(B)[T_HI - T0 - 1] / (T_HI - T0) / eps,
        })
args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
with open(args.out_prefix.with_suffix(".csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

# Widths every setting has.
widths = sorted(set.intersection(*({k[2] for k in agg if k[0] == n} for n in noises)), reverse=True)
SURFACE, MUTED, GRID = "#fcfcfb", "#52514e", "#e4e3df"
COLOR = {"bc": "#2a78d6", "dagger": "#eb6834"}
NAME = {"bc": "BC", "dagger": "DAgger"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
u = np.arange(1, T_MAX - T0 + 1)
laps_tag = f"{args.laps}-lap drives. " if args.laps > 1 else ""
for penalty in (False, True):
    fig, axes = plt.subplots(len(noises), len(widths), figsize=(3.0 * len(widths), 2.9 * len(noises)),
                             sharex=True, sharey=True, squeeze=False, facecolor=SURFACE)
    for r, noise in enumerate(noises):
        for c, w in enumerate(widths):
            ax = axes[r, c]
            ax.set_facecolor(SURFACE)
            ax.grid(True, color=GRID, lw=0.8, which="major")
            ax.spines[["top", "right"]].set_visible(False)
            ax.axvspan(5, T_HI - T0, color=GRID, alpha=0.35, lw=0)
            for method in ("bc", "dagger"):
                g = agg.get((noise, method, w, args.figure_budget))
                if not g:
                    continue
                B = cumulative(g, penalty)
                k, _ = fit(B)
                eps = float(np.mean(g["eps"]))
                col = COLOR[method]
                ax.plot(u, after_t0(B), color=col, lw=2, label=f"{NAME[method]} measured (k = {k:.2f})")
                ax.plot(u, eps * u, color=col, lw=1, ls=(0, (4, 3)), label=f"{NAME[method]}: T x epsilon")
                if method == "bc":
                    ax.plot(u, eps * u**2, color=col, lw=1, ls=(0, (1, 2)), label="BC: T^2 x epsilon")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(1, T_MAX - T0)
            ax.legend(fontsize=6.5, frameon=False, loc="upper left")
            if r == 0:
                ax.set_title(f"width {w:g} m", fontsize=10)
            if c == 0:
                ax.set_ylabel(setting_name(noise))
            if r == len(noises) - 1:
                ax.set_xlabel(f"steps since step {T0}")
    version = (f"crashed cars charged the maximum disagreement (4) for the rest of their {args.laps if args.laps > 1 else ''} lap{'s' if args.laps > 1 else ''}".replace("  ", " ")
               if penalty else "averaged over cars still driving; crashed cars drop out")
    fig.suptitle(f"{laps_tag}Disagreement added after step {T0}, log-log, {args.figure_budget // 1000}k labels; {version}.\n"
                 f"k is the fitted slope over the shaded range, up to step {T_HI} (1 = linear, 2 = quadratic). "
                 "Dashed: T x epsilon; dotted: T^2 x epsilon, from each method's held-out error epsilon.",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = args.out_prefix.with_name(args.out_prefix.name + ("_crash_penalty" if penalty else "") + ".png")
    fig.savefig(out, dpi=140, facecolor=SURFACE)
    print(f"wrote {out}")
print(f"wrote {args.out_prefix.with_suffix('.csv')}")
