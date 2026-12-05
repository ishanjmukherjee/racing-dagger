"""The expert: pure pursuit on the true centerline.

Each step the expert picks the point ``lookahead`` meters ahead of the car
along the centerline and steers onto the circle that leaves the car along its
heading and passes through that point. With the point at ``(x, y)`` in the
car's frame (``x`` forward, ``y`` left), that circle has curvature

    kappa = 2 y / (x^2 + y^2),

and the bicycle model follows it with wheel angle ``atan(wheelbase * kappa)``.
The command is that angle divided by ``max_steer``, clipped to [-1, 1].

The expert uses privileged information the learner never sees: the true
centerline and the car's exact position along it. Because it always aims
back at a point on the centerline, it gives a sensible label from states it
would never reach itself, such as a car drifting toward an edge or angled
badly. DAgger relies on that.

The lookahead point is interpolated between centerline points, so labels
change smoothly as the car moves. The expert ignores the steering rate limit
and the steering noise: its label is the command it wants executed.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from racing_dagger.car import CarConfig, CarState, initial_state, step
from racing_dagger.tracking import Tracker, TrackPosition, TrackTensors


@dataclass(frozen=True)
class ExpertConfig:
    lookahead: float = 6.0

    def __post_init__(self) -> None:
        if self.lookahead <= 0:
            raise ValueError("lookahead must be positive")


class PurePursuitExpert:
    def __init__(self, tracks: TrackTensors, car_config: CarConfig, config: ExpertConfig = ExpertConfig()):
        self.tracks = tracks
        self.car_config = car_config
        self.config = config

    def goal(self, position: TrackPosition) -> torch.Tensor:
        """Centerline point ``lookahead`` meters ahead of each car, ``(B, 2)``."""
        t = self.tracks
        track_id = position.track_id
        n = t.n_points[track_id]
        ds = t.ds[track_id]
        ahead = (position.s + self.config.lookahead) / ds
        base = torch.floor(ahead)
        frac = (ahead - base).unsqueeze(-1)
        i = torch.remainder(base.long(), n)
        j = torch.remainder(i + 1, n)
        return (1 - frac) * t.centerline[track_id, i] + frac * t.centerline[track_id, j]

    def act(self, position: TrackPosition, car: CarState) -> torch.Tensor:
        """Normalized steering commands ``(B,)`` in [-1, 1]."""
        rel = self.goal(position) - car.pos
        cos, sin = torch.cos(car.heading), torch.sin(car.heading)
        x = cos * rel[:, 0] + sin * rel[:, 1]
        y = -sin * rel[:, 0] + cos * rel[:, 1]
        curvature = 2 * y / (x.square() + y.square())
        angle = torch.atan(self.car_config.wheelbase * curvature)
        return (angle / self.car_config.max_steer).clamp(-1.0, 1.0)


@dataclass(frozen=True)
class LapResult:
    """Outcome of driving each car until it crashes or finishes its laps. Fields are ``(B,)``."""

    crashed: torch.Tensor
    laps: torch.Tensor
    mean_abs_lateral: torch.Tensor
    max_abs_lateral: torch.Tensor


def run_laps(
    expert: PurePursuitExpert,
    tracker: Tracker,
    car_config: CarConfig,
    track_id: torch.Tensor,
    laps: float,
    generator: torch.Generator | None = None,
    record: bool = False,
) -> tuple[LapResult, torch.Tensor | None]:
    """Let the expert drive each car from the start line for ``laps`` laps or until it crashes.

    Lateral statistics cover the steps before each car stops. With
    ``record``, also returns positions ``(T + 1, B, 2)``; a car's position
    stays fixed after it stops.
    """
    tracks = tracker.tracks
    n = len(track_id)
    zeros = torch.zeros(n, dtype=tracks.centerline.dtype, device=tracks.centerline.device)
    pos, heading = tracker.pose_at(track_id, zeros)
    car = initial_state(pos, heading, car_config, generator)
    where = tracker.locate(track_id, car.pos, car.heading)

    max_steps = math.ceil(1.05 * laps * tracks.length[track_id].max().item() / car_config.step_length)
    active = torch.ones(n, dtype=torch.bool, device=zeros.device)
    crashed = torch.zeros_like(active)
    steps = torch.zeros_like(zeros)
    sum_lat, max_lat = zeros.clone(), zeros.clone()
    path = [car.pos] if record else None
    for _ in range(max_steps):
        nxt = step(car, expert.act(where, car), car_config, generator)
        nxt_where = tracker.update(where, nxt.pos, nxt.heading)
        keep = active[:, None]
        car = CarState(
            pos=torch.where(keep, nxt.pos, car.pos),
            heading=torch.where(active, nxt.heading, car.heading),
            steer=torch.where(active, nxt.steer, car.steer),
            noise=torch.where(active, nxt.noise, car.noise),
        )
        where = _select(active, nxt_where, where)
        lat = where.lateral.abs()
        sum_lat += torch.where(active, lat, zeros)
        max_lat = torch.where(active, torch.maximum(max_lat, lat), max_lat)
        steps += active
        crashed |= active & where.off_track
        active &= ~where.off_track & (tracker.laps(where) < laps)
        if record:
            path.append(car.pos)
        if not active.any():
            break
    result = LapResult(
        crashed=crashed,
        laps=tracker.laps(where),
        mean_abs_lateral=sum_lat / steps.clamp(min=1),
        max_abs_lateral=max_lat,
    )
    return result, torch.stack(path) if record else None


def _select(mask: torch.Tensor, a: TrackPosition, b: TrackPosition) -> TrackPosition:
    """Fields of ``a`` where ``mask`` is true, of ``b`` elsewhere."""
    return TrackPosition(
        **{f.name: torch.where(mask, getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(TrackPosition)}
    )


def main(argv: list[str] | None = None) -> None:
    """Calibrate the expert: crash-free lap rate over a grid of lookaheads and steering noise levels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.collections import LineCollection

    from racing_dagger import plotstyle
    from racing_dagger.tracks import TrackSet, load_split
    from racing_dagger.viz import draw_track

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--tracks", type=Path, default=Path("data/tracks/train.npz"))
    parser.add_argument("--n-tracks", type=int, default=200, help="first N tracks of the split, one car each")
    parser.add_argument("--laps", type=float, default=2.0)
    parser.add_argument("--lookahead", type=float, nargs="+", default=[3.0, 4.5, 6.0, 8.0, 10.0, 12.0])
    parser.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/expert_calibration"))
    args = parser.parse_args(argv)

    torch.set_default_dtype(torch.float64)
    full = load_split(args.tracks)
    subset = TrackSet(full.tracks[: args.n_tracks], full.config, full.split, full.master_seed)
    tracks = TrackTensors.from_track_set(subset)
    track_id = torch.arange(tracks.n_tracks)

    rows = []
    rate = np.zeros((len(args.lookahead), len(args.noise)))
    for (a, lookahead), (b, noise) in itertools.product(enumerate(args.lookahead), enumerate(args.noise)):
        car_config = CarConfig(steer_noise=noise)
        tracker = Tracker(tracks, car_config.step_length)
        expert = PurePursuitExpert(tracks, car_config, ExpertConfig(lookahead=lookahead))
        gen = torch.Generator().manual_seed(args.seed)
        result, _ = run_laps(expert, tracker, car_config, track_id, args.laps, gen)
        ok = ~result.crashed
        rate[a, b] = ok.double().mean().item()
        row = {
            "lookahead": lookahead,
            "steer_noise": noise,
            "crash_free": rate[a, b],
            "mean_abs_lateral": result.mean_abs_lateral.mean().item(),
            "p99_max_abs_lateral": result.max_abs_lateral.quantile(0.99).item(),
        }
        rows.append(row)
        print(
            f"lookahead {lookahead:5.1f} m  noise {noise:4.2f}  crash-free {row['crash_free']:6.1%}  "
            f"mean |lateral| {row['mean_abs_lateral']:.2f} m  p99 max |lateral| {row['p99_max_abs_lateral']:.2f} m"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(
        json.dumps({"n_tracks": tracks.n_tracks, "laps": args.laps, "seed": args.seed, "rows": rows}, indent=2) + "\n"
    )

    plotstyle.setup()
    # A grid of many noise levels gets a wider panel, so its percentages don't run together.
    wide = len(args.noise) > 4
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(plotstyle.WIDTH, 5.0), facecolor=plotstyle.SURFACE,
                                 width_ratios=(1.3, 1) if wide else (1, 1), layout="constrained")
    im = ax.imshow(rate, cmap="viridis", vmin=0, vmax=1, aspect="auto", origin="lower")
    for (a, b), value in np.ndenumerate(rate):
        ax.text(b, a, f"{value:.0%}", ha="center", va="center", fontsize=plotstyle.SMALL,
                color="w" if value < 0.6 else "k")
    ax.set_xticks(range(len(args.noise)), [f"{v:g}" for v in args.noise])
    ax.set_yticks(range(len(args.lookahead)), [f"{v:g}" for v in args.lookahead])
    ax.set_xlabel("steering noise std (command units)")
    ax.set_ylabel("lookahead (m)")
    ax.set_title(f"Crash-free rate over {args.laps:g} laps,\n{tracks.n_tracks} tracks of {full.split}")
    fig.colorbar(im, ax=ax, shrink=0.8)

    # One lap at the default lookahead on the first track, colored by lateral offset.
    car_config = CarConfig()
    tracker = Tracker(tracks, car_config.step_length)
    expert = PurePursuitExpert(tracks, car_config)
    one = torch.zeros(1, dtype=torch.long)
    result, path = run_laps(expert, tracker, car_config, one, 1.0, record=True)
    xy = path[:, 0].numpy()
    lateral = tracker.locate(one.expand(len(xy)), path[:, 0], torch.zeros(len(xy))).lateral.numpy()
    draw_track(bx, subset[0], color_curvature=False)
    half = subset[0].width / 2
    scale = max(float(np.abs(lateral).max()), 0.05)
    lines = LineCollection(np.stack([xy[:-1], xy[1:]], axis=1), cmap="coolwarm", norm=plt.Normalize(-scale, scale), lw=2)
    lines.set_array(lateral[1:])
    bx.add_collection(lines)
    fig.colorbar(lines, ax=bx, shrink=0.8, label="lateral offset (m), + is left")
    bx.set_title(
        f"One lap on {full.split}[0], lookahead {expert.config.lookahead:g} m,\n"
        f"no noise; max |lateral| {result.max_abs_lateral.item():.2f} m of {half:g} m available"
    )
    plotstyle.save(fig, args.out / "calibration.png")
    plt.close(fig)
    print(f"wrote {args.out / 'calibration.png'} and {args.out / 'results.json'}")


if __name__ == "__main__":
    main()
