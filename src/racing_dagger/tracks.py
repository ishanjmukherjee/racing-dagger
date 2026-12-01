"""Procedural closed race tracks.

A track is a closed, non-self-intersecting centerline with constant width.
Control points are sampled around a circle with random angles and radii and
joined by a periodic cubic spline. The centerline is then resampled at uniform
arc-length spacing, and the tangent, left normal and signed curvature are
computed from the spline's derivatives.

Every control-point set is star-shaped around the origin, so the spline runs
counterclockwise. Half of the tracks are reversed so both driving directions
appear in each split.

A track is fully determined by its control points and its ``TrackConfig``.
Split files store only those, so the geometry is rebuilt identically on any
machine and the files stay small enough to commit.

Rejection sampling discards a candidate if

* its tightest turn has a radius below ``min_radius``, or
* two parts of the track that are far apart along the centerline come within
  ``width + clearance`` of each other, which catches self-intersections and
  corridors that touch or nearly touch.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

SPLIT_CODES = {"train": 0, "test": 1}
FORMAT_VERSION = 1


@dataclass(frozen=True)
class TrackConfig:
    """Parameters of the track distribution and of the centerline resampling.

    Lengths are in meters.
    """

    n_control_min: int = 8
    n_control_max: int = 14
    radius_min: float = 40.0
    radius_max: float = 80.0
    radius_jitter: float = 0.45
    angle_jitter: float = 0.6
    width: float = 8.0
    min_radius: float = 6.0
    clearance: float = 4.0
    spacing: float = 0.5
    max_attempts: int = 1000

    def __post_init__(self) -> None:
        if self.min_radius <= self.width / 2:
            raise ValueError(
                "min_radius must exceed width / 2, or the inner edge folds over itself"
            )
        if not 0 <= self.angle_jitter < 1:
            raise ValueError("angle_jitter must be in [0, 1) to keep control points ordered")
        if not 0 <= self.radius_jitter < 1:
            raise ValueError("radius_jitter must be in [0, 1) to keep radii positive")


@dataclass(frozen=True)
class Track:
    """Geometry of one closed track, sampled at ``n_points`` centerline points.

    Point ``i`` sits at arc length ``s[i] = i * ds``; the point after the last
    one is point 0. ``normal`` points to the driver's left, and ``curvature``
    is positive in left turns.
    """

    control: np.ndarray
    width: float
    centerline: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    curvature: np.ndarray
    length: float

    @property
    def n_points(self) -> int:
        return len(self.centerline)

    @property
    def ds(self) -> float:
        return self.length / self.n_points

    @property
    def s(self) -> np.ndarray:
        return np.arange(self.n_points) * self.ds

    @property
    def left(self) -> np.ndarray:
        return self.centerline + 0.5 * self.width * self.normal

    @property
    def right(self) -> np.ndarray:
        return self.centerline - 0.5 * self.width * self.normal

    @property
    def clockwise(self) -> bool:
        x, y = self.centerline.T
        signed_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        return bool(signed_area < 0)


def build_track(control: np.ndarray, config: TrackConfig) -> Track:
    """Fit a periodic spline through ``control`` and resample it uniformly."""
    control = np.asarray(control, dtype=np.float64)
    closed = np.vstack([control, control[:1]])
    # Centripetal parameterization avoids cusps and loops between close points.
    knots = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1) ** 0.5)])
    spline = CubicSpline(knots, closed, bc_type="periodic")

    dense_t = np.linspace(0.0, knots[-1], 64 * len(control) + 1)
    speed = np.linalg.norm(spline(dense_t, 1), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(dense_t))])
    length = float(arc[-1])

    n_points = max(int(round(length / config.spacing)), 16)
    t = np.interp(np.arange(n_points) * (length / n_points), arc, dense_t)
    d1 = spline(t, 1)
    d2 = spline(t, 2)
    d1_norm = np.linalg.norm(d1, axis=1)
    tangent = d1 / d1_norm[:, None]
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    curvature = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / d1_norm**3

    return Track(
        control=control,
        width=config.width,
        centerline=spline(t),
        tangent=tangent,
        normal=normal,
        curvature=curvature,
        length=length,
    )


def rejection_reason(track: Track, config: TrackConfig) -> str | None:
    """Return why ``track`` is invalid, or ``None`` if it passes every check."""
    if np.max(np.abs(track.curvature)) > 1.0 / config.min_radius:
        return "too_sharp"

    min_gap = config.width + config.clearance
    pairs = cKDTree(track.centerline).query_pairs(min_gap, output_type="ndarray")
    if len(pairs):
        index_gap = np.abs(pairs[:, 0] - pairs[:, 1])
        arc_gap = np.minimum(index_gap, track.n_points - index_gap) * track.ds
        # Nearby points along the curve are close in space by construction.
        # With curvature bounded by 1/min_radius, a chord shorter than min_gap
        # needs an arc longer than this only if the track has come back.
        min_arc = 2 * config.min_radius * np.arcsin(min(1.0, min_gap / (2 * config.min_radius)))
        if np.any(arc_gap > max(min_arc, min_gap) + 2 * track.ds):
            return "too_close"
    return None


def sample_control_points(rng: np.random.Generator, config: TrackConfig) -> np.ndarray:
    n = int(rng.integers(config.n_control_min, config.n_control_max + 1))
    step = 2 * np.pi / n
    angles = np.arange(n) * step + rng.uniform(-0.5, 0.5, n) * config.angle_jitter * step
    base = rng.uniform(config.radius_min, config.radius_max)
    radii = base * (1 + rng.uniform(-config.radius_jitter, config.radius_jitter, n))
    control = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
    if rng.random() < 0.5:
        control = control[::-1].copy()
    return control


def generate_track(
    master_seed: int, split: str, index: int, config: TrackConfig
) -> tuple[Track, dict[str, int]]:
    """Draw candidates from a generator keyed by (seed, split, index) until one passes.

    Returns the track and a count of rejections by reason.
    """
    rng = np.random.default_rng([master_seed, SPLIT_CODES[split], index])
    rejections: dict[str, int] = {}
    for _ in range(config.max_attempts):
        track = build_track(sample_control_points(rng, config), config)
        reason = rejection_reason(track, config)
        if reason is None:
            return track, rejections
        rejections[reason] = rejections.get(reason, 0) + 1
    raise RuntimeError(
        f"no valid track for {split}[{index}] after {config.max_attempts} attempts: {rejections}"
    )


@dataclass(frozen=True)
class TrackSet:
    """A split of tracks plus the config used to build them."""

    tracks: list[Track]
    config: TrackConfig
    split: str
    master_seed: int

    def __len__(self) -> int:
        return len(self.tracks)

    def __getitem__(self, i: int) -> Track:
        return self.tracks[i]

    def padded(self) -> dict[str, np.ndarray]:
        """Stack per-point arrays into ``(n_tracks, max_points, ...)`` arrays.

        Entries past ``n_points[i]`` are zero. The simulator should index
        track ``i`` modulo ``n_points[i]``.
        """
        n_points = np.array([t.n_points for t in self.tracks])
        m = int(n_points.max())
        out: dict[str, np.ndarray] = {
            "n_points": n_points,
            "length": np.array([t.length for t in self.tracks]),
            "ds": np.array([t.ds for t in self.tracks]),
            "width": np.array([t.width for t in self.tracks]),
        }
        for name in ("centerline", "tangent", "normal", "curvature"):
            first = getattr(self.tracks[0], name)
            arr = np.zeros((len(self.tracks), m, *first.shape[1:]))
            for i, t in enumerate(self.tracks):
                arr[i, : t.n_points] = getattr(t, name)
            out[name] = arr
        return out


def generate_split(split: str, n_tracks: int, master_seed: int, config: TrackConfig) -> tuple[TrackSet, dict[str, int]]:
    tracks = []
    rejections: dict[str, int] = {}
    for i in range(n_tracks):
        track, rej = generate_track(master_seed, split, i, config)
        tracks.append(track)
        for k, v in rej.items():
            rejections[k] = rejections.get(k, 0) + v
    return TrackSet(tracks, config, split, master_seed), rejections


def save_split(track_set: TrackSet, path: Path) -> None:
    """Save control points and config. Geometry is rebuilt by ``load_split``."""
    n_control = np.array([len(t.control) for t in track_set.tracks])
    control = np.zeros((len(track_set), int(n_control.max()), 2))
    for i, t in enumerate(track_set.tracks):
        control[i, : len(t.control)] = t.control
    meta = {
        "format_version": FORMAT_VERSION,
        "split": track_set.split,
        "master_seed": track_set.master_seed,
        "config": dataclasses.asdict(track_set.config),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, control=control, n_control=n_control, meta=json.dumps(meta))


def load_split(path: str | Path) -> TrackSet:
    with np.load(path) as f:
        control, n_control = f["control"], f["n_control"]
        meta = json.loads(str(f["meta"]))
    if meta["format_version"] != FORMAT_VERSION:
        raise ValueError(f"unsupported track file version {meta['format_version']}")
    config = TrackConfig(**meta["config"])
    tracks = [build_track(control[i, :k], config) for i, k in enumerate(n_control)]
    return TrackSet(tracks, config, meta["split"], meta["master_seed"])


def summarize(track_set: TrackSet) -> dict[str, float]:
    lengths = np.array([t.length for t in track_set.tracks])
    min_turn = np.array([1.0 / np.max(np.abs(t.curvature)) for t in track_set.tracks])
    cw = np.array([t.clockwise for t in track_set.tracks])
    return {
        "n_tracks": len(track_set),
        "length_mean": float(lengths.mean()),
        "length_min": float(lengths.min()),
        "length_max": float(lengths.max()),
        "tightest_turn_radius_median": float(np.median(min_turn)),
        "tightest_turn_radius_min": float(min_turn.min()),
        "fraction_clockwise": float(cw.mean()),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate train and test track splits.")
    parser.add_argument("--out", type=Path, default=Path("data/tracks"))
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--min-radius", type=float, default=TrackConfig.min_radius, help="tightest turn radius allowed, in meters"
    )
    parser.add_argument("--width", type=float, default=TrackConfig.width, help="track width, in meters")
    args = parser.parse_args(argv)

    config = TrackConfig(min_radius=args.min_radius, width=args.width)
    summary = {"master_seed": args.seed, "config": dataclasses.asdict(config), "splits": {}}
    for split, n in (("train", args.n_train), ("test", args.n_test)):
        track_set, rejections = generate_split(split, n, args.seed, config)
        save_split(track_set, args.out / f"{split}.npz")
        stats = summarize(track_set)
        stats["rejections"] = rejections
        stats["acceptance_rate"] = n / (n + sum(rejections.values()))
        summary["splits"][split] = stats
        print(split, json.dumps(stats))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
