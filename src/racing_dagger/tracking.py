"""Where each car is on its track, and whether it has left it.

For every car the tracker keeps the index of the nearest centerline point and
the car's position in that point's frame:

* ``s``: arc length along the centerline, in [0, track length),
* ``lateral``: signed distance from the centerline, positive to the driver's
  left,
* ``heading_error``: car heading minus centerline heading, in [-pi, pi),
* ``progress``: total signed distance driven along the centerline since the
  car was placed, which keeps counting across the start line, so laps are
  ``progress / length``,
* ``off_track``: whether ``|lateral|`` exceeds half the track width. The car
  is treated as a point at its rear axle.

Each step searches only a small window of centerline points around the
previous nearest point, so the cost does not grow with track length. The
window is sized from the largest distance a car can move in a step. On the
inside of a turn of radius ``r`` the nearest point moves ``r / (r - |lateral|)``
times faster than the car, so the window is scaled by that factor at the
track edge in the tightest turn. Tracks keep far-apart sections at least
``width + clearance`` apart, so the nearest point inside the window is the
nearest point overall for any car still on the track.

Positions come from the frame of the nearest centerline point, not from an
exact projection onto the spline. With 0.5 m point spacing and turns no
tighter than 6 m, this puts ``lateral`` within about 0.01 m of the exact
value.

Crashes are checked only at step ends. A car moving 0.5 m per step on an arc
of radius at least 4.6 m strays at most 0.01 m from the chord between step
ends, so a car cannot leave and re-enter the track unnoticed within a step.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from racing_dagger.car import wrap_angle
from racing_dagger.tracks import TrackSet


@dataclass(frozen=True)
class TrackTensors:
    """Geometry of ``K`` tracks padded to ``M`` points, as tensors.

    Per-point arrays are ``(K, M, ...)``, zero past ``n_points[k]``. Per-track
    arrays are ``(K,)``.
    """

    centerline: torch.Tensor
    tangent: torch.Tensor
    normal: torch.Tensor
    curvature: torch.Tensor
    n_points: torch.Tensor
    ds: torch.Tensor
    length: torch.Tensor
    width: torch.Tensor

    @classmethod
    def from_track_set(
        cls,
        track_set: TrackSet,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> TrackTensors:
        padded = track_set.padded()
        dtype = dtype or torch.get_default_dtype()

        def tensor(name: str, kind: torch.dtype = dtype) -> torch.Tensor:
            return torch.as_tensor(padded[name], device=device).to(kind)

        return cls(
            centerline=tensor("centerline"),
            tangent=tensor("tangent"),
            normal=tensor("normal"),
            curvature=tensor("curvature"),
            n_points=tensor("n_points", torch.long),
            ds=tensor("ds"),
            length=tensor("length"),
            width=tensor("width"),
        )

    @property
    def n_tracks(self) -> int:
        return self.n_points.shape[0]

    @property
    def max_points(self) -> int:
        return self.centerline.shape[1]

    @property
    def left(self) -> torch.Tensor:
        """Left edge points, ``(K, M, 2)``. Entries past ``n_points`` are meaningless."""
        return self.centerline + 0.5 * self.width[:, None, None] * self.normal

    @property
    def right(self) -> torch.Tensor:
        """Right edge points, ``(K, M, 2)``."""
        return self.centerline - 0.5 * self.width[:, None, None] * self.normal

    def points_within(self, distance: float) -> int:
        """Most centerline points spanned by moving ``distance`` meters inside any track.

        The nearest centerline point moves fastest on the inside edge of the
        tightest turn, ``r / (r - width / 2)`` times faster than the car.
        """
        max_curvature = self.curvature.abs().amax(dim=1)
        edge_factor = 1.0 / (1.0 - max_curvature * self.width / 2)
        if torch.any(edge_factor <= 0):
            raise ValueError("a track turns tighter than half its width; the edge folds over")
        return math.ceil((distance * edge_factor / self.ds).max().item())


@dataclass(frozen=True)
class TrackPosition:
    """Track-relative position of ``B`` cars. Every field is ``(B,)``."""

    track_id: torch.Tensor
    index: torch.Tensor
    s: torch.Tensor
    lateral: torch.Tensor
    heading_error: torch.Tensor
    progress: torch.Tensor
    off_track: torch.Tensor


class Tracker:
    """Locates cars on their tracks and follows them from step to step."""

    def __init__(self, tracks: TrackTensors, max_step: float, extra_points: int = 2):
        """``max_step`` is the farthest a car can move in one step, in meters."""
        self.tracks = tracks
        self.window = tracks.points_within(max_step) + extra_points
        self.offsets = torch.arange(-self.window, self.window + 1, device=tracks.n_points.device)

    def locate(self, track_id: torch.Tensor, pos: torch.Tensor, heading: torch.Tensor) -> TrackPosition:
        """Find cars by searching every point of their track, and start ``progress`` at zero."""
        t = self.tracks
        dist2 = (t.centerline[track_id] - pos[:, None, :]).square().sum(-1)
        padding = torch.arange(t.max_points, device=pos.device)[None, :] >= t.n_points[track_id, None]
        index = dist2.masked_fill(padding, math.inf).argmin(dim=1)
        s, lateral, heading_error, off_track = self._frame(track_id, index, pos, heading)
        return TrackPosition(
            track_id=track_id,
            index=index,
            s=s,
            lateral=lateral,
            heading_error=heading_error,
            progress=torch.zeros_like(s),
            off_track=off_track,
        )

    def update(self, prev: TrackPosition, pos: torch.Tensor, heading: torch.Tensor) -> TrackPosition:
        """Follow cars from ``prev`` to their new poses."""
        t = self.tracks
        track_id = prev.track_id
        n = t.n_points[track_id]
        candidates = torch.remainder(prev.index[:, None] + self.offsets[None, :], n[:, None])
        points = t.centerline[track_id[:, None], candidates]
        best = (points - pos[:, None, :]).square().sum(-1).argmin(dim=1)
        index = candidates.gather(1, best[:, None]).squeeze(1)

        s, lateral, heading_error, off_track = self._frame(track_id, index, pos, heading)
        length = t.length[track_id]
        delta = torch.remainder(s - prev.s + length / 2, length) - length / 2
        return TrackPosition(
            track_id=track_id,
            index=index,
            s=s,
            lateral=lateral,
            heading_error=heading_error,
            progress=prev.progress + delta,
            off_track=off_track,
        )

    def laps(self, position: TrackPosition) -> torch.Tensor:
        """Laps driven since the car was placed, as a float; negative if driving backward."""
        return position.progress / self.tracks.length[position.track_id]

    def pose_at(
        self,
        track_id: torch.Tensor,
        s: torch.Tensor,
        lateral: torch.Tensor | float = 0.0,
        heading_offset: torch.Tensor | float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Position and heading of a car at arc length ``s``, offset ``lateral`` to the left.

        ``s`` is rounded to the nearest centerline point. ``heading_offset`` is
        added to the centerline heading there.
        """
        t = self.tracks
        n = t.n_points[track_id]
        index = torch.remainder(torch.round(s / t.ds[track_id]).long(), n)
        lateral = torch.as_tensor(lateral, dtype=s.dtype, device=s.device)
        pos = t.centerline[track_id, index] + lateral[..., None] * t.normal[track_id, index]
        tangent = t.tangent[track_id, index]
        heading = wrap_angle(torch.atan2(tangent[:, 1], tangent[:, 0]) + heading_offset)
        return pos, heading

    def _frame(
        self, track_id: torch.Tensor, index: torch.Tensor, pos: torch.Tensor, heading: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t = self.tracks
        offset = pos - t.centerline[track_id, index]
        tangent = t.tangent[track_id, index]
        normal = t.normal[track_id, index]
        along = (offset * tangent).sum(-1)
        lateral = (offset * normal).sum(-1)
        length = t.length[track_id]
        s = torch.remainder(index * t.ds[track_id] + along, length)
        heading_error = wrap_angle(heading - torch.atan2(tangent[:, 1], tangent[:, 0]))
        off_track = lateral.abs() > t.width[track_id] / 2
        return s, lateral, heading_error, off_track


def main(argv: list[str] | None = None) -> None:
    """Drive cars with constant steering from random starting poses and mark where they crash."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    from racing_dagger import plotstyle
    from racing_dagger.car import CarConfig, initial_state, step
    from racing_dagger.tracks import load_split
    from racing_dagger.viz import draw_track

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--tracks", type=Path, default=Path("data/tracks/train.npz"))
    parser.add_argument("--track", type=int, default=0)
    parser.add_argument("--n-cars", type=int, default=40)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/tracking_demo.png"))
    args = parser.parse_args(argv)

    torch.set_default_dtype(torch.float64)
    track_set = load_split(args.tracks)
    track = track_set[args.track]
    config = CarConfig()
    tracker = Tracker(TrackTensors.from_track_set(TrackSet([track], track_set.config, track_set.split, 0)), config.step_length)

    gen = torch.Generator().manual_seed(args.seed)
    n = args.n_cars
    track_id = torch.zeros(n, dtype=torch.long)
    s0 = torch.rand(n, generator=gen) * track.length
    lat0 = (torch.rand(n, generator=gen) - 0.5) * 0.5 * track.width
    pos, heading = tracker.pose_at(track_id, s0, lat0)
    commands = (torch.rand(n, generator=gen) - 0.5) * 0.3

    car = initial_state(pos, heading, config)
    where = tracker.locate(track_id, car.pos, car.heading)
    xy, lateral, alive = [car.pos], [where.lateral], [torch.ones(n, dtype=torch.bool)]
    crashed = where.off_track.clone()
    for _ in range(int(args.seconds / config.dt)):
        car = step(car, commands, config)
        where = tracker.update(where, car.pos, car.heading)
        alive.append(~crashed)
        crashed |= where.off_track
        xy.append(car.pos)
        lateral.append(where.lateral)
    xy, lateral, alive = torch.stack(xy), torch.stack(lateral), torch.stack(alive)

    plotstyle.setup()
    fig, ax = plt.subplots(figsize=(plotstyle.WIDTH, 8.6), facecolor=plotstyle.SURFACE, layout="constrained")
    draw_track(ax, track, color_curvature=False)
    half = track.width / 2
    norm = plt.Normalize(-half, half)
    for i in range(n):
        keep = alive[:, i].numpy()
        path = xy[keep, i].numpy()
        segments = list(zip(path[:-1], path[1:]))
        lines = LineCollection(segments, cmap="coolwarm", norm=norm, lw=1.5)
        lines.set_array(lateral[keep, i].numpy()[1:])
        ax.add_collection(lines)
        ax.plot(*path[0], "o", color="k", ms=3.5)
        if crashed[i]:
            ax.plot(*path[-1], "x", color="k", ms=8, mew=1.8)
    fig.colorbar(lines, ax=ax, shrink=0.6, label="lateral offset (m), + is left")
    ax.set_title(
        f"train[{args.track}]: {n} cars with constant steering in [-0.15, 0.15] for {args.seconds:g} s\n"
        f"dots: starts, crosses: crashes ({int(crashed.sum())} of {n})"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plotstyle.save(fig, args.out)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
