"""Example expert demonstration rollouts drawn overhead on the real track.

Generates expert collection rollouts as the sweeps collect them (starting
centered and aligned at random points on the collection tracks, the expert
driving under the given steering noise) and ranks them by their largest
sideways offset over the first 100 m. Draws two from the low end (almost
no deviation), two from the middle and two from the high end, each on its
own stretch of track: the track as a gray band with black edges, a dashed
centerline and the expert's path. Beside each, a 6 m close-up around the
point of largest offset, since a narrow track is thin at the scale of a 100 m
stretch.

Usage: uv run python scripts/plot_expert_examples.py OUT.png [--width 2] [--noise 0]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from racing_dagger.car import CarConfig
from racing_dagger.rollout import RacingEnv, _where, sample_starts

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("out", type=Path)
parser.add_argument("--width", type=float, default=2.0)
parser.add_argument("--noise", type=float, default=0.0)
parser.add_argument("--rollouts", type=int, default=500)
parser.add_argument("--meters", type=float, default=100.0, help="length of each rollout drawn")
parser.add_argument("--select-tracks", type=int, default=100)
args = parser.parse_args()

tracks_file = Path("data/tracks" if args.width == 8 else f"data/tracks_w{args.width:g}") / "train.npz"
env = RacingEnv.from_split(tracks_file, car=CarConfig(steer_noise=args.noise))
t = env.tracks
steps = int(round(args.meters / env.car_config.step_length))
g = torch.Generator().manual_seed(0)
usable = torch.arange(t.n_tracks - args.select_tracks)
state = env.reset(*sample_starts(env, args.rollouts, generator=g, track_ids=usable), generator=g)
start_index = state.where.index.clone()
track_id = state.where.track_id.clone()
active = torch.ones(args.rollouts, dtype=torch.bool)
pos = np.full((steps + 1, args.rollouts, 2), np.nan)
lat = np.full((steps + 1, args.rollouts), np.nan)
pos[0], lat[0] = state.car.pos.numpy(), state.where.lateral.numpy()
for k in range(steps):
    state = _where(active, env.step(state, env.expert_action(state), g), state)
    pos[k + 1, active.numpy()] = state.car.pos[active].numpy()
    lat[k + 1, active.numpy()] = state.where.lateral[active].numpy()
    active &= ~state.where.off_track

max_off = np.nanmax(np.abs(lat), axis=0)
order = np.argsort(max_off)
n = len(order)
picks = [("almost no deviation", order[[int(0.02 * n), int(0.10 * n)]]),
         ("a little", order[[int(0.50 * n), int(0.60 * n)]]),
         ("quite a bit", order[[n - 1, n - 3]])]

SURFACE, MUTED, EDGE, ROAD, PATH = "#fcfcfb", "#52514e", "#0b0b0b", "#e4e3df", "#eb6834"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
half = args.width / 2
ZOOM = 6.0  # meters across the close-up


def section(k, i0, length_pts):
    """Centerline and edges of track k from point i0 over length_pts points, wrapping."""
    npts = int(t.n_points[k])
    idx = (i0 + np.arange(-40, length_pts + 40)) % npts
    c = t.centerline[k, idx].numpy()
    nrm = t.normal[k, idx].numpy()
    return c, c + half * nrm, c - half * nrm


def draw(ax, i, center, side, lw):
    k = int(track_id[i])
    length_pts = int(np.ceil(args.meters * 1.1 / float(t.ds[k])))
    c, left, right = section(k, int(start_index[i]), length_pts)
    ax.fill(np.concatenate([left[:, 0], right[::-1, 0]]), np.concatenate([left[:, 1], right[::-1, 1]]),
            color=ROAD, lw=0)
    for edge in (left, right):
        ax.plot(edge[:, 0], edge[:, 1], color=EDGE, lw=1.2)
    ax.plot(c[:, 0], c[:, 1], color=MUTED, lw=0.8, ls=(0, (4, 3)))
    p = pos[:, i][~np.isnan(pos[:, i, 0])]
    ax.plot(p[:, 0], p[:, 1], color=PATH, lw=lw, solid_capstyle="round")
    ax.set_aspect("equal")
    ax.set_xlim(center[0] - side / 2, center[0] + side / 2)
    ax.set_ylim(center[1] - side / 2, center[1] + side / 2)
    ax.set_xticks([])
    ax.set_yticks([])
    return p


fig = plt.figure(figsize=(15, 10.5), facecolor=SURFACE)
grid = fig.add_gridspec(2, 6, width_ratios=[1.6, 1] * 3, hspace=0.32, wspace=0.08)
for col, (label, idxs) in enumerate(picks):
    for row, i in enumerate(idxs):
        main = fig.add_subplot(grid[row, 2 * col])
        close = fig.add_subplot(grid[row, 2 * col + 1])
        p = pos[:, i][~np.isnan(pos[:, i, 0])]
        span = max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) + 10
        draw(main, i, (p.min(0) + p.max(0)) / 2, span, lw=2)
        main.plot(*p[0], "o", color=EDGE, ms=5, zorder=5)
        main.annotate("start", p[0], textcoords="offset points", xytext=(5, 5), fontsize=8, color=MUTED)
        j = int(np.nanargmax(np.abs(lat[:, i])))
        draw(close, i, pos[j, i], ZOOM, lw=3)
        main.add_patch(plt.Rectangle(pos[j, i] - ZOOM / 2, ZOOM, ZOOM, fill=False, ec=MUTED, lw=1))
        main.set_title(f"{label}\nlargest offset {max_off[i] * 100:.0f} cm (edge at {half * 100:.0f} cm)",
                       fontsize=9, loc="left")
        close.set_title(f"{ZOOM:g} m close-up", fontsize=8, color=MUTED)
        for ax in (main, close):
            for spine in ax.spines.values():
                spine.set_color("#b0afa8")
fig.suptitle(f"Expert demonstration rollouts on {args.width:g} m tracks, collection noise {args.noise:g}: "
             f"first {args.meters:g} m, drawn overhead\n"
             f"Orange: expert's path; gray band: track; dashed: centerline. Chosen by largest sideways offset "
             f"among {args.rollouts} rollouts: 2nd and 10th percentile, 50th and 60th, and the two largest.",
             fontsize=10)
fig.savefig(args.out, dpi=140, facecolor=SURFACE, bbox_inches="tight")
print("largest offset percentiles over rollouts (cm):",
      ", ".join(f"p{q}: {np.quantile(max_off, q / 100) * 100:.0f}" for q in (2, 10, 50, 90, 99)),
      f"max {max_off.max() * 100:.0f}")
print(f"wrote {args.out}")
