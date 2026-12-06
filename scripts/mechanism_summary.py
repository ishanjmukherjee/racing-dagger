"""Compare behavior cloning across the settings that test why small collection noise helps it.

Each setting is a sweep directory of 200-step-rollout runs; the label of
each is given on the command line as LABEL=DIR. For every track width the
first figure plots mean crash-free rate against labels (seeds 0-9, so every
setting has the same seeds), behavior cloning as solid lines and DAgger,
where a setting has it, dashed. The second plots behavior cloning's
disagreement with the expert on its own driving states divided by its
held-out error on expert states (geometric mean over seeds): near 1 when
what it learned from expert states carries over to its own, large when it
does not. A CSV holds both per setting, width and budget.

Usage:
  uv run python scripts/mechanism_summary.py OUT_PREFIX LABEL=DIR [LABEL=DIR ...] [--widths 3 2.5 2] [--dagger LABEL ...]
writes OUT_PREFIX.png, OUT_PREFIX_own_over_heldout.png and OUT_PREFIX.csv.
--widths limits the panels (default: every width more than two settings
cover); --dagger draws DAgger only for those settings (default: all).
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
from matplotlib.legend_handler import HandlerTuple

from racing_dagger import plotstyle
from racing_dagger.plotstyle import GRID, MUTED, SURFACE

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out_prefix", type=Path)
parser.add_argument("settings", nargs="+", help="LABEL=DIR")
parser.add_argument("--widths", type=float, nargs="+")
parser.add_argument("--dagger", nargs="+")
args = parser.parse_args()
SEEDS = set(range(10))
out = args.out_prefix
settings = [(a.split("=", 1)[0], Path(a.split("=", 1)[1])) for a in args.settings]

runs = defaultdict(list)  # (label, method, width, budget) -> list of (crash_free, own, heldout)
for label, root in settings:
    for report in root.glob("*/report.json"):
        m = re.match(r"(bc|dagger)_w([\d.]+)_N(\d+)_seed(\d+)", report.parent.name)
        if int(m[4]) not in SEEDS:
            continue
        r = json.loads(report.read_text())
        runs[(label, m[1], float(m[2]), int(m[3]))].append(
            (r["eval"]["crash_free"], r["eval"]["learner_state_mse"], r["train"]["val_mse"]))
# Only widths that more than two settings cover; the baselines alone also have 8 m.
widths = sorted(args.widths or {w for w in {k[2] for k in runs} if len({k[0] for k in runs if k[2] == w}) > 2},
                reverse=True)

rows = []
for (label, method, w, b), v in sorted(runs.items()):
    v = np.array(v)
    rows.append({"setting": label, "method": method, "width": w, "budget": b, "seeds": len(v),
                 "crash_free_mean": v[:, 0].mean(), "crash_free_se": v[:, 0].std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan,
                 "own_over_heldout_geomean": float(np.exp(np.mean(np.log(v[:, 1] / v[:, 2]))))})
out.parent.mkdir(parents=True, exist_ok=True)
with open(out.with_suffix(".csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

PALETTE = ["#0b0b0b", "#8c8c8c", "#2a78d6", "#7fb1ea", "#eb6834", "#f2a37a", "#2e9e5b", "#8d5bd6",
           "#c9a227", "#d6457a"]
color = {label: PALETTE[i % len(PALETTE)] for i, (label, _) in enumerate(settings)}
plotstyle.setup()
NCOLS = min(3, len(widths))
NROWS = -(-len(widths) // NCOLS)


def panel_grid():
    """Up to three width panels per row; a slot left empty in the last row holds the legend."""
    fig, grid = plt.subplots(NROWS, NCOLS, figsize=(plotstyle.WIDTH, 1.6 + 3.1 * NROWS), sharex=True,
                             sharey=True, squeeze=False, facecolor=SURFACE, layout="constrained")
    flat = list(grid.flat)
    for i, ax in enumerate(flat[:len(widths)]):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xscale("log")
        if i + NCOLS >= len(widths):  # no panel below this one
            ax.set_xlabel("labels")
            ax.xaxis.set_tick_params(labelbottom=True)
    for ax in flat[len(widths):]:
        ax.axis("off")
    return fig, flat[:len(widths)], flat[len(widths):]


def legend(fig, axes, spare, handles, labels, **kwargs):
    """The figure's legend: in the grid's empty slot if it has one, else under the panels."""
    if spare:
        # Long setting names take two lines, to fit the slot's width.
        labels = [label.replace(", ", ",\n") if len(label) > 25 else label for label in labels]
        spare[0].legend(handles, labels, loc="center", frameon=False, handlelength=2.4, **kwargs)
    else:
        fig.legend(handles, labels, loc="outside lower center", ncol=min(3, len(labels)), frameon=False, **kwargs)


def ylabel(fig, axes, text):
    if NROWS > 1:
        fig.supylabel(text, fontsize=plotstyle.FONT, color=MUTED)
    else:
        axes[0].set_ylabel(text)


fig, axes, spare = panel_grid()
drawn = defaultdict(dict)  # setting -> method -> a line, for the legend
for ax, w in zip(axes, widths):
    for label, _ in settings:
        for method, ls, lw in (("bc", "-", 2.2), ("dagger", (0, (4, 3)), 1.6)):
            sel = [r for r in rows if r["setting"] == label and r["method"] == method and r["width"] == w]
            if not sel or (method == "dagger" and args.dagger and label not in args.dagger):
                continue
            line, = ax.plot([r["budget"] for r in sel], [100 * r["crash_free_mean"] for r in sel],
                            color=color[label], ls=ls, lw=lw, marker="o" if method == "bc" else None, ms=4.5)
            drawn[label].setdefault(method, line)
    ax.set_title(f"width {w:g} m")
ylabel(fig, axes, "crash-free (%)")
# One entry per setting: its solid BC line, beside its dashed DAgger line where DAgger is drawn.
labels = [label for label, _ in settings if label in drawn]
handles = [tuple(drawn[label][m] for m in ("bc", "dagger") if m in drawn[label]) for label in labels]
legend(fig, axes, spare, handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
       title="BC solid, DAgger dashed")
fig.suptitle(plotstyle.wrap("Behavior cloning (solid) and DAgger (dashed) under each setting, seeds 0-9, "
                            "200-step rollouts, noise-free evaluation"))
plotstyle.save(fig, out.with_suffix(".png"))

fig, axes, spare = panel_grid()
for ax, w in zip(axes, widths):
    for label, _ in settings:
        sel = [r for r in rows if r["setting"] == label and r["method"] == "bc" and r["width"] == w]
        if sel:
            ax.plot([r["budget"] for r in sel], [r["own_over_heldout_geomean"] for r in sel], color=color[label],
                    lw=2.2, marker="o", ms=4.5, label=label)
    ax.set_yscale("log")
    ax.axhline(1, color=MUTED, lw=1.1, ls=(0, (2, 2)))
    ax.set_title(f"width {w:g} m")
ylabel(fig, axes, "own-state / held-out error (BC)")
entries = {}
for ax in axes:
    for h, l in zip(*ax.get_legend_handles_labels()):
        entries.setdefault(l, h)
legend(fig, axes, spare, list(entries.values()), list(entries))
fig.suptitle(plotstyle.wrap("Behavior cloning: disagreement on its own driving states over held-out error on "
                            "expert states (geometric mean over seeds 0-9)"))
second = out.with_name(out.name + "_own_over_heldout.png")
plotstyle.save(fig, second)
print(f"wrote {out.with_suffix('.png')}, {second} and {out.with_suffix('.csv')}")
