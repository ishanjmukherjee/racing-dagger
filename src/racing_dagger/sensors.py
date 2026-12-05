"""Distance-ray sensors: what the learner sees.

Each car carries a fan of rays at fixed angles relative to its heading. A ray
reads the distance from the car's rear axle to the first track edge it
crosses, capped at ``max_range``. Angles are positive to the driver's left,
and rays are ordered from rightmost to leftmost.

Each track edge is the polyline through its edge points, closed back to the
first point. A ray's reading is the smallest ``t >= 0`` with

    origin + t * direction = a + u * (b - a),   0 <= u <= 1,

over edge segments ``a -> b``, found with two 2D cross products per segment.

Only segments near the car are checked. A car on the track is inside the
corridor, so a ray's first edge crossing is reached along a straight line
that stays inside the corridor. Moving ``max_range`` meters inside the
corridor spans at most ``TrackTensors.points_within(max_range)`` centerline
points, and edge point ``i`` sits beside centerline point ``i``, so searching
that many segments either side of the car's nearest centerline point finds
the first crossing. For a car off the track the readings are not guaranteed,
but a car off the track has crashed.

Work and memory scale with ``batch * n_rays * window``. With the defaults and
the committed tracks the window is about 180 points either side, so each car
checks about 6,600 ray-segment pairs per step.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from racing_dagger.tracking import TrackTensors


@dataclass(frozen=True)
class RayConfig:
    """Ray fan. ``fov`` is the total spread in radians; ``max_range`` is in meters."""

    n_rays: int = 9
    fov: float = math.pi
    max_range: float = 30.0

    def __post_init__(self) -> None:
        if self.n_rays < 1:
            raise ValueError("n_rays must be at least 1")
        if not 0 <= self.fov <= 2 * math.pi:
            raise ValueError("fov must be in [0, 2 pi]")
        if self.max_range <= 0:
            raise ValueError("max_range must be positive")

    def angles(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Ray angles relative to the heading, ``(n_rays,)``, from right to left.

        A 2 pi fan spaces rays evenly around the car without repeating the ray
        straight behind it.
        """
        if self.n_rays == 1:
            return torch.zeros(1, device=device, dtype=dtype)
        if self.fov >= 2 * math.pi:
            k = torch.arange(self.n_rays, device=device, dtype=dtype)
            return -math.pi + 2 * math.pi * k / self.n_rays
        return torch.linspace(-self.fov / 2, self.fov / 2, self.n_rays, device=device, dtype=dtype)


class RaySensor:
    """Casts every car's rays against the edges of its track."""

    def __init__(self, tracks: TrackTensors, config: RayConfig = RayConfig(), extra_points: int = 2):
        self.tracks = tracks
        self.config = config
        self.window = tracks.points_within(config.max_range) + extra_points
        device, dtype = tracks.centerline.device, tracks.centerline.dtype
        self.angles = config.angles(device, dtype)
        self.offsets = torch.arange(-self.window, self.window + 1, device=device)
        # (K, 2, M, 2): both edges of every track.
        self.edges = torch.stack([tracks.left, tracks.right], dim=1)

    def read(
        self, track_id: torch.Tensor, index: torch.Tensor, pos: torch.Tensor, heading: torch.Tensor
    ) -> torch.Tensor:
        """Ray distances ``(B, n_rays)`` in meters.

        ``index`` is each car's nearest centerline point, as
        ``TrackPosition.index`` from the tracker.
        """
        n = self.tracks.n_points[track_id][:, None]
        start = torch.remainder(index[:, None] + self.offsets[None, :], n)
        end = torch.remainder(start + 1, n)
        edges = self.edges[track_id]  # (B, 2, M, 2)
        a = _gather_points(edges, start)  # (B, S, 2)
        b = _gather_points(edges, end)

        angle = heading[:, None] + self.angles[None, :]
        direction = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1)  # (B, R, 2)
        return cast_rays(pos, direction, a, b, self.config.max_range)


def _gather_points(edges: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Points ``index`` (B, W) of both edges (B, 2, M, 2), as ``(B, 2 W, 2)``."""
    idx = index[:, None, :, None].expand(-1, 2, -1, 2)
    return edges.gather(2, idx).flatten(1, 2)


# Fraction of a segment's length. Large enough to absorb float32 rounding at
# track coordinates of a few hundred meters, and 50 micrometers on 0.5 m
# segments, so it does not move readings measurably.
_VERTEX_SLACK = 1e-4


def _cross(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]


def cast_rays(
    origin: torch.Tensor, direction: torch.Tensor, a: torch.Tensor, b: torch.Tensor, max_range: float
) -> torch.Tensor:
    """Distance along each ray to the nearest segment it crosses, capped at ``max_range``.

    ``origin`` is ``(B, 2)``, unit ``direction`` is ``(B, R, 2)``, and segment
    endpoints ``a`` and ``b`` are ``(B, S, 2)``. Returns ``(B, R)``.
    """
    seg = (b - a)[:, None, :, :]  # (B, 1, S, 2)
    rel = (a - origin[:, None, :])[:, None, :, :]  # (B, 1, S, 2)
    d = direction[:, :, None, :]  # (B, R, 1, 2)
    denom = _cross(d, seg)  # (B, R, S)
    parallel = denom.abs() < 1e-12
    safe = torch.where(parallel, torch.ones_like(denom), denom)
    t = _cross(rel, seg) / safe
    u = _cross(rel, d) / safe
    # Stretch each segment by a sliver at both ends. Without it, rounding can
    # put a ray that passes exactly through a shared vertex just outside both
    # segments, and the ray sees through the edge.
    hit = ~parallel & (t >= 0) & (u >= -_VERTEX_SLACK) & (u <= 1 + _VERTEX_SLACK)
    t = torch.where(hit, t, torch.full_like(t, math.inf))
    return t.amin(dim=-1).clamp(max=max_range)


def main(argv: list[str] | None = None) -> None:
    """Draw a few cars' rays on a track next to the readings the learner receives."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Polygon

    from racing_dagger import plotstyle
    from racing_dagger.tracking import Tracker
    from racing_dagger.tracks import TrackSet, load_split

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--tracks", type=Path, default=Path("data/tracks/train.npz"))
    parser.add_argument("--track", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/sensors_demo.png"))
    args = parser.parse_args(argv)

    torch.set_default_dtype(torch.float64)
    track_set = load_split(args.tracks)
    track = track_set[args.track]
    tracks = TrackTensors.from_track_set(TrackSet([track], track_set.config, track_set.split, 0))
    tracker = Tracker(tracks, 1.0)
    config = RayConfig()
    sensor = RaySensor(tracks, config)

    # Three cars: on a gentle section, approaching the tightest turn, and
    # off center and angled inside that turn.
    apex = int(np.argmax(np.abs(track.curvature)))
    gentle = int(np.argmin(np.abs(track.curvature)))
    s = torch.tensor([gentle, apex - 30, apex], dtype=torch.float64) * track.ds
    lateral = torch.tensor([0.0, -1.2, 2.0])
    offset = torch.tensor([0.0, 0.15, -0.4])
    labels = ["centered,\ngentle section", "1.2 m right,\n15 m before tightest turn", "2 m left, angled,\nat the apex"]
    track_id = torch.zeros(3, dtype=torch.long)
    pos, heading = tracker.pose_at(track_id, s, lateral, offset)
    where = tracker.locate(track_id, pos, heading)
    dist = sensor.read(track_id, where.index, pos, heading)

    angles = sensor.angles.numpy()
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, config.n_rays))
    plotstyle.setup()
    fig, axes = plt.subplots(2, 3, figsize=(plotstyle.WIDTH, 7.4), gridspec_kw={"height_ratios": [1.3, 1]},
                             facecolor=plotstyle.SURFACE, layout="constrained")
    for bx in axes[1, 1:]:
        bx.sharey(axes[1, 0])
    for c in range(3):
        ax, bx = axes[0, c], axes[1, c]
        p, h, r = pos[c].numpy(), heading[c].item(), dist[c].numpy()
        dirs = np.stack([np.cos(h + angles), np.sin(h + angles)], axis=1)
        hits = p + dirs * r[:, None]

        for edge in (track.left, track.right):
            closed = np.vstack([edge, edge[:1]])
            ax.plot(closed[:, 0], closed[:, 1], color="0.15", lw=1.2)
        center = np.vstack([track.centerline, track.centerline[:1]])
        ax.plot(center[:, 0], center[:, 1], color="0.6", lw=0.8, ls="--")
        for k in range(config.n_rays):
            capped = r[k] >= config.max_range - 1e-9
            ax.plot([p[0], hits[k, 0]], [p[1], hits[k, 1]], color=colors[k], lw=1.3, ls=":" if capped else "-")
            ax.plot(*hits[k], "o", color=colors[k], ms=4.5, mfc="white" if capped else colors[k])
        fwd = np.array([np.cos(h), np.sin(h)])
        left = np.array([-fwd[1], fwd[0]])
        body = np.array([p + 1.4 * fwd, p - 0.8 * fwd + 0.6 * left, p - 0.8 * fwd - 0.6 * left])
        ax.add_patch(Polygon(body, color="crimson", zorder=5))
        pts = np.vstack([hits, p[None]])
        mid = 0.5 * (pts.min(0) + pts.max(0))
        span = 0.5 * (pts.max(0) - pts.min(0)).max() + 4
        ax.set_xlim(mid[0] - span, mid[0] + span)
        ax.set_ylim(mid[1] - span, mid[1] + span)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(labels[c])

        # Readings stand on end above their bars, and every other angle is
        # labeled, so that neighbors' text does not collide.
        bars = bx.bar(range(config.n_rays), r, color=colors)
        for bar, value in zip(bars, r):
            bx.text(bar.get_x() + bar.get_width() / 2, value + 0.6, f"{value:.1f}", ha="center", va="bottom",
                    rotation=90, fontsize=plotstyle.SMALL)
        bx.axhline(config.max_range, color="0.5", ls=":", lw=1)
        bx.set_xticks(range(config.n_rays), [f"{np.rad2deg(a):+.0f}°" if k % 2 == 0 else ""
                                             for k, a in enumerate(angles)])
        bx.set_ylim(0, config.max_range * 1.3)
        if c == 0:
            bx.set_ylabel("distance to edge (m)")
        else:
            bx.tick_params(labelleft=False)
        bx.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        f"{config.n_rays} rays over {np.rad2deg(config.fov):.0f}°, range {config.max_range:g} m on "
        f"train[{args.track}].\nBottom: the readings the learner receives, right to left. "
        "Dotted rays see no edge within range."
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plotstyle.save(fig, args.out)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
