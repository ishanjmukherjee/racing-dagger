from pathlib import Path

import numpy as np
import pytest

from racing_dagger.tracks import (
    TrackConfig,
    build_track,
    generate_split,
    generate_track,
    load_split,
    rejection_reason,
    save_split,
)

CONFIG = TrackConfig()
DATA = Path(__file__).resolve().parents[1] / "data" / "tracks"


@pytest.fixture(scope="module")
def tracks():
    return generate_split("train", 20, 0, CONFIG)[0].tracks


def test_generation_is_deterministic():
    a, _ = generate_track(0, "train", 7, CONFIG)
    b, _ = generate_track(0, "train", 7, CONFIG)
    c, _ = generate_track(0, "test", 7, CONFIG)
    np.testing.assert_array_equal(a.control, b.control)
    assert not np.allclose(a.control[: len(c.control)], c.control[: len(a.control)])


def test_uniform_spacing_and_closure(tracks):
    for t in tracks:
        closed = np.vstack([t.centerline, t.centerline[:1]])
        steps = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        np.testing.assert_allclose(steps, t.ds, rtol=0.02)
        assert abs(t.ds - CONFIG.spacing) < 0.01


def test_frame_is_orthonormal_and_left_handed(tracks):
    for t in tracks:
        np.testing.assert_allclose(np.linalg.norm(t.tangent, axis=1), 1, atol=1e-12)
        np.testing.assert_allclose(np.sum(t.tangent * t.normal, axis=1), 0, atol=1e-12)
        cross = t.tangent[:, 0] * t.normal[:, 1] - t.tangent[:, 1] * t.normal[:, 0]
        np.testing.assert_allclose(cross, 1, atol=1e-12)


def test_curvature_matches_heading_change(tracks):
    for t in tracks:
        heading = np.unwrap(np.arctan2(t.tangent[:, 1], t.tangent[:, 0]))
        discrete = np.diff(heading) / t.ds
        midpoint = 0.5 * (t.curvature[1:] + t.curvature[:-1])
        np.testing.assert_allclose(discrete, midpoint, atol=2e-3)


def test_simple_closed_curve_turns_once(tracks):
    for t in tracks:
        total_turn = np.sum(t.curvature) * t.ds
        expected = -2 * np.pi if t.clockwise else 2 * np.pi
        assert abs(total_turn - expected) < 0.05


def test_accepted_tracks_pass_checks(tracks):
    for t in tracks:
        assert rejection_reason(t, CONFIG) is None
        assert np.abs(t.curvature).max() <= 1 / CONFIG.min_radius


def test_rejects_sharp_and_overlapping_tracks():
    strict = TrackConfig(min_radius=10.0)
    square = 50 * np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=float)
    assert rejection_reason(build_track(square, strict), strict) is None

    spike = square.copy()
    spike[0] = [5, 0]
    assert rejection_reason(build_track(spike, strict), strict) == "too_sharp"

    # A stadium whose straights are 11 m apart: every turn is legal, but the
    # straights are closer than width + clearance = 12 m.
    loose = TrackConfig(min_radius=4.5)
    r, half = 5.5, 40.0
    arc = np.linspace(-np.pi / 2, np.pi / 2, 7)[:-1]
    stadium = np.vstack(
        [
            [[x, -r] for x in np.arange(-half, half, 4)],
            np.stack([half + r * np.cos(arc), r * np.sin(arc)], axis=1),
            [[x, r] for x in np.arange(half, -half, -4)],
            np.stack([-half - r * np.cos(arc), -r * np.sin(arc)], axis=1),
        ]
    )
    track = build_track(stadium, loose)
    assert np.abs(track.curvature).max() <= 1 / loose.min_radius
    assert rejection_reason(track, loose) == "too_close"


def test_both_directions_appear():
    track_set, _ = generate_split("train", 40, 0, CONFIG)
    cw = [t.clockwise for t in track_set.tracks]
    assert 0 < sum(cw) < len(cw)


def test_save_load_round_trip(tmp_path, tracks):
    from racing_dagger.tracks import TrackSet

    path = tmp_path / "tracks.npz"
    save_split(TrackSet(tracks, CONFIG, "train", 0), path)
    loaded = load_split(path)
    assert loaded.split == "train" and loaded.config == CONFIG
    for a, b in zip(tracks, loaded.tracks):
        np.testing.assert_array_equal(a.centerline, b.centerline)
        np.testing.assert_array_equal(a.curvature, b.curvature)


def test_padded_arrays(tracks):
    from racing_dagger.tracks import TrackSet

    p = TrackSet(tracks, CONFIG, "train", 0).padded()
    m = p["n_points"].max()
    assert p["centerline"].shape == (len(tracks), m, 2)
    i = int(np.argmin(p["n_points"]))
    n = p["n_points"][i]
    np.testing.assert_array_equal(p["centerline"][i, :n], tracks[i].centerline)
    assert np.all(p["centerline"][i, n:] == 0)


@pytest.mark.parametrize("split", ["train", "test"])
def test_committed_splits_match_generator(split):
    """The committed files must be what the current code generates."""
    path = DATA / f"{split}.npz"
    if not path.exists():
        pytest.skip(f"{path} not generated")
    loaded = load_split(path)
    for i in range(10):
        regenerated, _ = generate_track(loaded.master_seed, split, i, loaded.config)
        np.testing.assert_allclose(loaded[i].control, regenerated.control, rtol=0, atol=1e-12)
