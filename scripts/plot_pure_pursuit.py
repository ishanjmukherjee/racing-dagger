"""How the pure-pursuit expert steers, drawn on a test track.

Left: one car off the centerline. The expert takes the centerline point
``lookahead`` meters ahead of the car's position along the track, writes it
in the car's frame as (x forward, y left), and steers onto the circle that
leaves the car along its heading and passes through that point, curvature
2y / (x^2 + y^2). Middle: cars started at different offsets and angles on the
same stretch, driven by the expert without noise; each heads back to the
centerline. Right: the expert's lap of the whole track, colored by its
steering command.

Usage: uv run python scripts/plot_pure_pursuit.py OUT.png [--width 3] [--track 0]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon

from racing_dagger import plotstyle
from racing_dagger.plotstyle import MUTED, SURFACE
from racing_dagger.rollout import RacingEnv
from racing_dagger.tracks import load_split

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("out", type=Path)
parser.add_argument("--width", type=float, default=3.0)
parser.add_argument("--track", type=int, default=0)
args = parser.parse_args()
torch.set_default_dtype(torch.float64)
torch.set_grad_enabled(False)

split = Path("data/tracks" if args.width == 8 else f"data/tracks_w{args.width:g}") / "test.npz"
track = load_split(split).tracks[args.track]
env = RacingEnv.from_split(split, n_tracks=args.track + 1)
cfg, lookahead = env.car_config, env.expert.config.lookahead
half = args.width / 2
tid = torch.tensor([args.track])

ROAD, EDGE, CAR, GOAL, ARC = "#ecebe7", "#2b2b2a", "#2a78d6", "#eb6834", "#eb6834"
plotstyle.setup()

curv = np.abs(track.curvature)
bend = int(np.argmax(np.convolve(curv, np.ones(40) / 40, mode="same")))
s0 = (bend - int(9 / track.ds)) % track.n_points * track.ds


def draw_road(ax, lo, hi):
    """Track band, edges and dashed centerline between arc lengths lo and hi (meters)."""
    idx = np.arange(int(lo / track.ds), int(hi / track.ds) + 1) % track.n_points
    left, right, c = track.left[idx], track.right[idx], track.centerline[idx]
    ax.add_patch(Polygon(np.vstack([left, right[::-1]]), color=ROAD, lw=0, zorder=0))
    for e in (left, right):
        ax.plot(*e.T, color=EDGE, lw=1.2, zorder=1)
    ax.plot(*c.T, color=MUTED, lw=0.8, ls=(0, (5, 4)), zorder=1)
    return np.vstack([left, right])


def car_shape(pos, heading, length=2.5, width=1.0):
    """Car outline: a box from the rear axle forward by the wheelbase, with a pointed nose."""
    pts = np.array([[-0.4, -width / 2], [length - 0.3, -width / 2], [length + 0.2, 0], [length - 0.3, width / 2],
                    [-0.4, width / 2]])
    c, s = np.cos(heading), np.sin(heading)
    return pts @ np.array([[c, s], [-s, c]]) + pos


# Placed by hand, in inches from the top left: the one decision and the full
# lap down the left, each with its notes below it, and the long stretch of
# recoveries down the right. Each panel keeps its data's aspect, centered at
# the top of its box.
W, H = plotstyle.WIDTH, 10.2
fig = plt.figure(figsize=(W, H), facecolor=SURFACE)


def place(x, top, w, h):
    return fig.add_axes((x / W, 1 - (top + h) / H, w / W, h / H), anchor="N")


axes = [place(0.3, 0.95, 6.4, 3.75), place(7.1, 1.75, 2.9, 6.3), place(0.3, 7.0, 6.4, 3.0)]
for ax in axes:
    ax.set_facecolor(SURFACE)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)

ax = axes[0]
lat0, head0 = -0.6 * half, -0.3
state = env.reset(tid, torch.tensor([s0]), lat0, head0)
pos, heading = state.car.pos[0].numpy(), state.car.heading[0].item()
goal = env.expert.goal(state.where)[0].numpy()
command = env.expert_action(state)[0].item()
rel = goal - pos
cos, sin = np.cos(heading), np.sin(heading)
x, y = cos * rel[0] + sin * rel[1], -sin * rel[0] + cos * rel[1]
kappa = 2 * y / (x**2 + y**2)
pts = draw_road(ax, s0 - 1.5, s0 + lookahead + 2.5)
foot = env.tracker.pose_at(tid, state.where.s)[0][0].numpy()

r = 1 / kappa
center = pos + r * np.array([-sin, cos])
sweep = 2 * np.arctan2(y, x)
t = np.linspace(0, sweep, 60)
arc = np.stack([center[0] + r * np.sin(heading + t), center[1] - r * np.cos(heading + t)], axis=1)
ax.plot(*arc.T, color=ARC, lw=2.2, zorder=3, label=f"circle the expert steers onto (radius {abs(r):.1f} m)")
t_more = np.linspace(sweep, sweep + 0.6 * np.sign(sweep), 20)
more = np.stack([center[0] + r * np.sin(heading + t_more), center[1] - r * np.cos(heading + t_more)], axis=1)
ax.plot(*more.T, color=ARC, lw=1, ls=(0, (2, 2)), zorder=3)

idx = np.arange(int(state.where.s.item() / track.ds), int((state.where.s.item() + lookahead) / track.ds) + 1)
ahead = track.centerline[idx % track.n_points]
ax.plot(*np.vstack([foot, ahead, goal]).T, color=GOAL, lw=4, alpha=0.25, solid_capstyle="round", zorder=2,
        label=f"{lookahead:g} m along the centerline")
ax.plot([pos[0], foot[0]], [pos[1], foot[1]], color=MUTED, lw=0.8, ls=(0, (1, 2)), zorder=2)
ax.add_patch(Polygon(car_shape(pos, heading, 1.2, 0.5), closed=True, fc=CAR, ec="white", lw=0.8, zorder=4))
ax.plot(*goal, "o", color=GOAL, ms=9, mec="white", mew=1.2, zorder=5, label="lookahead point")

fwd, left = np.array([cos, sin]), np.array([-sin, cos])
ax.annotate("", xy=pos + x * fwd, xytext=pos, arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1}, zorder=3)
ax.annotate("", xy=pos + x * fwd + y * left, xytext=pos + x * fwd,
            arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1}, zorder=3)
box = {"fc": SURFACE, "ec": "none", "pad": 1, "alpha": 0.85}
ax.text(*(pos + 0.5 * x * fwd - 1.5 * left), f"x = {x:.2f} m\n(car's heading)", color=MUTED, ha="center", va="center",
        fontsize=plotstyle.SMALL, bbox=box, zorder=6)
ax.text(*(pos + x * fwd + 0.5 * y * left + 0.45 * fwd), f"y = {y:.2f} m", color=MUTED, ha="right", va="center",
        fontsize=plotstyle.SMALL, bbox=box, zorder=6)
ax.text(*(pos - 0.6 * fwd - 0.5 * left), "car", color=CAR, ha="center", va="center", fontsize=plotstyle.SMALL,
        zorder=6)

lo, hi = pts.min(0) - 0.6, pts.max(0) + 0.6
ax.set_xlim(lo[0], hi[0])
ax.set_ylim(lo[1], hi[1])
legend = ax.legend(loc="upper left", frameon=False, bbox_to_anchor=(0, -0.02), borderaxespad=0)
ax.set_title(f"One decision: car {abs(lat0):.2f} m {'left' if lat0 > 0 else 'right'} of center, "
             f"angled {abs(np.degrees(head0)):.0f}° {'left' if head0 > 0 else 'right'}")
ax.annotate(f"curvature 2y / (x² + y²) = {kappa:.3f} /m;\nwheel angle atan(wheelbase · curvature) = "
            f"{np.degrees(np.arctan(cfg.wheelbase * kappa)):.1f}°;\ncommand = wheel angle / max steer "
            f"({np.degrees(cfg.max_steer):.0f}°) = {command:+.2f}",
            xy=(0, 0), xycoords=legend, xytext=(0, -8), textcoords="offset points", ha="left", va="top",
            fontsize=plotstyle.SMALL, color=MUTED)

ax = axes[1]
span = 34
pts = draw_road(ax, s0 - 2, s0 + span)
starts = [(0.8 * half, 0.0), (-0.8 * half, 0.0), (0.0, 0.25), (0.0, -0.25), (0.6 * half, -0.2), (-0.5 * half, 0.3)]
lat = torch.tensor([a for a, _ in starts])
hd = torch.tensor([b for _, b in starts])
state = env.reset(tid.repeat(len(starts)), torch.full((len(starts),), s0), lat, hd)
start_heading = state.car.heading.numpy()
paths, alive = [state.car.pos.numpy()], np.ones(len(starts), dtype=bool)
for _ in range(int(span / cfg.step_length)):
    state = env.step(state, env.expert_action(state))
    alive &= ~state.where.off_track.numpy()
    paths.append(np.where(alive[:, None], state.car.pos.numpy(), np.nan))
paths = np.array(paths)
PALETTE = ["#2a78d6", "#2e9e5b", "#8d5bd6", "#c9a227", "#d6457a", "#0b0b0b"]
for k, (a, b) in enumerate(starts):
    ax.plot(*paths[:, k].T, color=PALETTE[k], lw=1.6, zorder=3,
            label=f"start {a:+.2f} m, {np.degrees(b):+.0f}°")
    p0 = paths[0, k]
    ax.add_patch(Polygon(car_shape(p0, start_heading[k], 1.6, 0.6), closed=True, fc=PALETTE[k], ec="white", lw=0.6,
                         zorder=4))
lo, hi = pts.min(0) - 1, pts.max(0) + 1
ax.set_xlim(hi[0], lo[0])
ax.set_ylim(hi[1], lo[1])
ax.legend(loc="upper center", frameon=False, bbox_to_anchor=(0.5, -0.01), borderaxespad=0,
          title="offset and angle at the start\n(+ is left)")
ax.set_title("From off-center starts it steers\nback to the centerline (view\nrotated 180° so the cars drive\ndown the page)")

ax = axes[2]
c = np.vstack([track.left, track.left[:1]])
d = np.vstack([track.right, track.right[:1]])
ax.add_patch(Polygon(np.vstack([c, d[::-1]]), color=ROAD, lw=0, zorder=0))
for e in (c, d):
    ax.plot(*e.T, color=EDGE, lw=0.8)
state = env.reset(tid, torch.tensor([0.0]))
pos, cmd, lats = [state.car.pos[0].numpy()], [], []
for _ in range(env.steps_for_laps(1.0, tid)):
    a = env.expert_action(state)
    cmd.append(a.item())
    lats.append(abs(state.where.lateral.item()))
    state = env.step(state, a)
    pos.append(state.car.pos[0].numpy())
    if env.laps(state).item() >= 1:
        break
pos = np.array(pos)
seg = LineCollection(np.stack([pos[:-1], pos[1:]], axis=1), cmap="coolwarm", norm=plt.Normalize(-1, 1), lw=2.2)
seg.set_array(np.array(cmd))
ax.add_collection(seg)
p, tg = track.centerline[0], track.tangent[0]
ax.annotate("", xy=p + 10 * tg, xytext=p, arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 1.4})
ext = np.vstack([track.left, track.right])
lo, hi = ext.min(0) - 2, ext.max(0) + 2
ax.set_xlim(lo[0], hi[0])
ax.set_ylim(lo[1], hi[1])
ax.apply_aspect()
frame = ax.get_position()
cb = fig.colorbar(seg, cax=fig.add_axes((frame.x1 + 0.15 / W, frame.y0 + 0.1 * frame.height, 0.14 / W, 0.8 * frame.height)))
cb.set_label("steering command\n(+ is left, ±1 is full lock)", color=MUTED)
cb.outline.set_visible(False)
ax.set_title(f"A full lap, colored by command\n(largest offset {max(lats):.2f} m)")
rect = [track.centerline[(np.arange(int((s0 - 2) / track.ds), int((s0 + span) / track.ds)) % track.n_points)]]
ax.plot(*rect[0].T, color=GOAL, lw=7, alpha=0.45, zorder=5, solid_capstyle="round")
ax.set_xlabel("orange: the stretch in the other panels", color=MUTED, fontsize=plotstyle.SMALL)

fig.suptitle(plotstyle.wrap(f"The pure-pursuit expert on a {args.width:g} m test track: aim at the centerline point "
                            f"{lookahead:g} m ahead along the track and steer onto the circle through it"),
             y=1 - 0.08 / H, va="top")
args.out.parent.mkdir(parents=True, exist_ok=True)
plotstyle.save(fig, args.out)
print(f"wrote {args.out}")
