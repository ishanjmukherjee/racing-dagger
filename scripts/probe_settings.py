"""How strongly policies trained under different settings steer back toward the center.

The same probe as scripts/probe_steering.py: on straight stretches of the
test tracks of one width (no turn tighter than 100 m within 20 m either
side), place the car with its wheels straight at a range of sideways offsets
(pointing along the track) and heading errors (on the centerline), and
record the mean command. For each setting, given as LABEL=SWEEP_DIR, it
probes the BC and DAgger policies at one budget (seeds 0-4, or as many as
exist) and reports the slope of command against offset within 0.3 m of the
center and against heading error within 0.1 rad, each divided by the
expert's slope: 1 means the policy corrects as hard as the expert, 0 not at
all.

Usage:
  uv run python scripts/probe_settings.py OUT_PREFIX LABEL=SWEEP_DIR [...] [--width 2] [--budget 10000]
writes OUT_PREFIX.png and OUT_PREFIX.csv.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from racing_dagger import plotstyle
from racing_dagger.plotstyle import GRID, MUTED, SURFACE
from racing_dagger.policy import MLPPolicy
from racing_dagger.rollout import ObsConfig, RacingEnv
from racing_dagger.runs import require_runs

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out_prefix", type=Path)
parser.add_argument("settings", nargs="+", help="LABEL=SWEEP_DIR")
parser.add_argument("--width", type=float, default=2.0)
parser.add_argument("--budget", type=int, default=10000)
parser.add_argument("--seeds", type=int, default=5)
args = parser.parse_args()
torch.set_grad_enabled(False)

split = Path("data/tracks" if args.width == 8 else f"data/tracks_w{args.width:g}") / "test.npz"
envs = {steer: RacingEnv.from_split(split, obs=ObsConfig(steer=steer)) for steer in (True, False)}
t = envs[True].tracks
rng = np.random.default_rng(0)
points = []
for k in range(t.n_tracks):
    n = int(t.n_points[k])
    curv = t.curvature[k, :n].abs().numpy()
    window = np.max([np.roll(curv, j) for j in range(-40, 41)], axis=0)
    straight = np.flatnonzero(window < 0.01)
    if len(straight):
        points += [(k, int(i)) for i in rng.choice(straight, size=min(3, len(straight)), replace=False)]
track_id = torch.tensor([p[0] for p in points])
s = torch.tensor([p[1] for p in points], dtype=torch.float32) * t.ds[track_id]
half = args.width / 2
offsets = np.linspace(-0.9, 0.9, 19) * half
headings = np.linspace(-0.25, 0.25, 21)


def probe(policy, lateral, heading):
    env = envs[True] if policy is None else envs[policy.obs_dim == envs[True].obs_dim]
    state = env.reset(track_id, s, torch.full_like(s, lateral), torch.full_like(s, heading))
    command = env.expert_action(state) if policy is None else policy(env.observe(state)).clamp(-1, 1)
    return command.mean().item()


def curves(policy):
    return (np.array([probe(policy, x, 0.0) for x in offsets]), np.array([probe(policy, 0.0, x) for x in headings]))


def slope(xs, ys, within):
    near = np.abs(xs) <= within
    return np.polyfit(xs[near], ys[near], 1)[0]


exp_lat, exp_head = curves(None)
exp_slopes = slope(offsets, exp_lat, 0.3), slope(headings, exp_head, 0.1)

rows, lateral_curves = [], {}
for item in args.settings:
    label, root = item.split("=", 1)
    require_runs(root)
    for method in ("bc", "dagger"):
        paths = [root + f"/{method}_w{args.width:g}_N{args.budget}_seed{i}/policy.pt" for i in range(args.seeds)]
        paths = [p for p in paths if Path(p).exists()]
        if not paths:
            continue
        lat, head = zip(*(curves(MLPPolicy.load(p)) for p in paths))
        lat_rel = [slope(offsets, c, 0.3) / exp_slopes[0] for c in lat]
        head_rel = [slope(headings, c, 0.1) / exp_slopes[1] for c in head]
        lateral_curves[(label, method)] = np.mean(lat, axis=0)
        rows.append({"setting": label, "method": method, "width": args.width, "budget": args.budget,
                     "seeds": len(paths),
                     "offset_slope_vs_expert": float(np.mean(lat_rel)),
                     "offset_slope_vs_expert_min": float(np.min(lat_rel)),
                     "offset_slope_vs_expert_max": float(np.max(lat_rel)),
                     "heading_slope_vs_expert": float(np.mean(head_rel)),
                     "heading_slope_vs_expert_min": float(np.min(head_rel)),
                     "heading_slope_vs_expert_max": float(np.max(head_rel))})
        r = rows[-1]
        print(f"{label:28s} {method:6s} offset {r['offset_slope_vs_expert']:5.2f} "
              f"[{r['offset_slope_vs_expert_min']:.2f}, {r['offset_slope_vs_expert_max']:.2f}]  heading "
              f"{r['heading_slope_vs_expert']:5.2f} [{r['heading_slope_vs_expert_min']:.2f}, "
              f"{r['heading_slope_vs_expert_max']:.2f}]  ({len(paths)} seeds)")

args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
with open(args.out_prefix.with_suffix(".csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

PALETTE = ["#0b0b0b", "#8c8c8c", "#2a78d6", "#2e9e5b", "#eb6834", "#8d5bd6", "#c9a227", "#d6457a"]
labels = list(dict.fromkeys(r["setting"] for r in rows))
color = {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(labels)}
plotstyle.setup()
# The curves on the left with their legend under them; the slopes on the right, one row per policy.
fig, axd = plt.subplot_mosaic([["curves", "slopes"], ["legend", "slopes"]], figsize=(plotstyle.WIDTH, 7.4),
                              facecolor=SURFACE, layout="constrained",
                              gridspec_kw={"width_ratios": [1.1, 1], "height_ratios": [2.2, 1]})
ax = axd["curves"]
ax.set_facecolor(SURFACE)
ax.grid(True, color=GRID, lw=0.8)
ax.spines[["top", "right"]].set_visible(False)
ax.plot(offsets, exp_lat, color=MUTED, lw=2.4, ls=(0, (4, 3)), label="expert")
for (label, method), c in lateral_curves.items():
    if method == "bc":
        ax.plot(offsets, c, color=color[label], lw=2.2, label=f"BC, {label}")
ax.set_xlabel(f"sideways offset from centerline (m),\n+ is left; track edge at +-{half:g} m")
ax.set_ylabel("steering command (+ is left)")
ax.set_title("BC placed off-center on a\nstraight, wheels straight")
axd["legend"].axis("off")
axd["legend"].legend(*ax.get_legend_handles_labels(), loc="upper center", frameon=False)

ax = axd["slopes"]
ax.set_facecolor(SURFACE)
ax.grid(True, axis="x", color=GRID, lw=0.8)
ax.spines[["top", "right"]].set_visible(False)
names = [f"{r['setting']}, {'BC' if r['method'] == 'bc' else 'DAgger'}" for r in rows]
y = np.arange(len(rows))[::-1]
for yi, r in zip(y, rows):
    c = color[r["setting"]]
    filled = r["method"] == "bc"
    ax.plot([r["offset_slope_vs_expert_min"], r["offset_slope_vs_expert_max"]], [yi + 0.14] * 2, color=c, lw=1.5)
    ax.plot(r["offset_slope_vs_expert"], yi + 0.14, "o", color=c, mfc=c if filled else SURFACE, ms=8, mew=1.5)
    ax.plot([r["heading_slope_vs_expert_min"], r["heading_slope_vs_expert_max"]], [yi - 0.14] * 2, color=c, lw=1.5)
    ax.plot(r["heading_slope_vs_expert"], yi - 0.14, "^", color=c, mfc=c if filled else SURFACE, ms=8, mew=1.5)
ax.axvline(1, color=MUTED, lw=1.1, ls=(0, (2, 2)))
ax.axvline(0, color=MUTED, lw=1.1)
ax.set_yticks(y, names)
# Aligned with the axes' right end, as it is wider than the axes and would spill past the figure's edge.
ax.set_xlabel("correction slope / expert's\n(o: sideways offset, ^: heading error;\nbars: range over seeds)",
              loc="right", multialignment="center")
ax.set_title("How hard each policy corrects,\nrelative to the expert")
fig.suptitle(f"Steering probe on {args.width:g} m straights, {args.budget // 1000}k labels, mean over seeds")
plotstyle.save(fig, args.out_prefix.with_suffix(".png"))
print(f"wrote {args.out_prefix.with_suffix('.png')} and {args.out_prefix.with_suffix('.csv')}")
