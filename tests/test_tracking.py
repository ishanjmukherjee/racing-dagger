import math

import numpy as np
import pytest
import torch

from racing_dagger.car import CarConfig, initial_state, step
from racing_dagger.tracks import TrackConfig, generate_split
from racing_dagger.tracking import Tracker, TrackTensors

F64 = torch.float64
CAR = CarConfig()


@pytest.fixture(scope="module")
def track_set():
    return generate_split("train", 6, 0, TrackConfig())[0]


@pytest.fixture(scope="module")
def tracks(track_set):
    return TrackTensors.from_track_set(track_set, dtype=F64)


@pytest.fixture(scope="module")
def tracker(tracks):
    return Tracker(tracks, CAR.step_length)


def assert_same_s(actual, expected, length, atol):
    """Arc lengths agree modulo the lap length, so 0 and length - 1e-15 count as equal."""
    length = torch.as_tensor(length, dtype=actual.dtype)
    gap = torch.remainder(actual - expected + length / 2, length) - length / 2
    assert gap.abs().max().item() <= atol


def follow_centerline(tracker, where, config=CAR, gain=0.5):
    """Test-only steering law that holds the centerline: feedforward on curvature plus feedback."""
    t = tracker.tracks
    kappa = t.curvature[where.track_id, where.index]
    delta = (
        torch.atan(config.wheelbase * kappa)
        - where.heading_error
        - torch.atan(gain * where.lateral)
    )
    return delta / config.max_steer


def drive(tracker, track_id, s0, steps, lateral0=0.0, config=CAR, seed=0, controller=follow_centerline):
    gen = torch.Generator().manual_seed(seed)
    pos, heading = tracker.pose_at(track_id, s0, lateral0)
    car = initial_state(pos, heading, config, gen)
    where = tracker.locate(track_id, car.pos, car.heading)
    history = [where]
    cars = [car]
    for _ in range(steps):
        car = step(car, controller(tracker, where, config), config, gen)
        where = tracker.update(where, car.pos, car.heading)
        history.append(where)
        cars.append(car)
    return cars, history


def test_track_tensors_match_track_set(track_set, tracks):
    assert tracks.n_tracks == len(track_set)
    for k, track in enumerate(track_set.tracks):
        n = track.n_points
        assert tracks.n_points[k] == n
        np.testing.assert_array_equal(tracks.centerline[k, :n].numpy(), track.centerline)
        assert tracks.length[k].item() == pytest.approx(track.length)
        assert tracks.ds[k].item() == pytest.approx(track.ds)
        assert tracks.width[k].item() == track.width


def test_locate_points_on_the_frame(track_set, tracker):
    track = track_set[2]
    index = torch.arange(0, track.n_points, 37)
    track_id = torch.full_like(index, 2)
    lateral = torch.linspace(-3.5, 3.5, len(index), dtype=F64)
    centerline = torch.as_tensor(track.centerline)[index]
    normal = torch.as_tensor(track.normal)[index]
    tangent = torch.as_tensor(track.tangent)[index]
    heading = torch.atan2(tangent[:, 1], tangent[:, 0]) + 0.2

    where = tracker.locate(track_id, centerline + lateral[:, None] * normal, heading)
    torch.testing.assert_close(where.index, index)
    torch.testing.assert_close(where.lateral, lateral, rtol=0, atol=1e-9)
    assert_same_s(where.s, index.to(F64) * track.ds, track.length, atol=1e-9)
    torch.testing.assert_close(where.heading_error, torch.full_like(lateral, 0.2), rtol=0, atol=1e-9)
    assert not where.off_track.any()
    assert torch.all(where.progress == 0)


def test_pose_at_round_trips_through_locate(tracks, tracker):
    gen = torch.Generator().manual_seed(0)
    n = 200
    track_id = torch.randint(0, tracks.n_tracks, (n,), generator=gen)
    s = torch.rand(n, generator=gen, dtype=F64) * tracks.length[track_id]
    lateral = (torch.rand(n, generator=gen, dtype=F64) - 0.5) * 7.0
    offset = (torch.rand(n, generator=gen, dtype=F64) - 0.5) * 2.0
    pos, heading = tracker.pose_at(track_id, s, lateral, offset)
    where = tracker.locate(track_id, pos, heading)

    ds = tracks.ds[track_id]
    snapped = torch.remainder(torch.round(s / ds) * ds, tracks.length[track_id])
    assert_same_s(where.s, snapped, tracks.length[track_id], atol=1e-6)
    torch.testing.assert_close(where.lateral, lateral, rtol=0, atol=1e-9)
    torch.testing.assert_close(where.heading_error, offset, rtol=0, atol=1e-9)


def test_lateral_and_off_track_at_the_edges(tracks, tracker):
    n = 4
    track_id = torch.zeros(n, dtype=torch.long)
    half = tracks.width[0].item() / 2
    lateral = torch.tensor([half - 1e-3, -(half - 1e-3), half + 1e-3, -(half + 1e-3)], dtype=F64)
    pos, heading = tracker.pose_at(track_id, torch.full((n,), 50.0, dtype=F64), lateral)
    where = tracker.locate(track_id, pos, heading)
    assert where.off_track.tolist() == [False, False, True, True]
    assert (where.lateral > 0).tolist() == [True, False, True, False]


def test_window_search_matches_global_search(tracks, tracker):
    """Following cars step by step finds the same nearest point as a full search."""
    noisy = CarConfig(steer_noise=0.15, noise_corr=0.9)
    n = tracks.n_tracks * 4
    track_id = torch.arange(n) % tracks.n_tracks
    s0 = torch.linspace(0, 1, n, dtype=F64) * tracks.length[track_id]
    cars, history = drive(tracker, track_id, s0, 600, config=noisy)
    for car, where in zip(cars, history):
        on = ~where.off_track
        full = tracker.locate(track_id, car.pos, car.heading)
        torch.testing.assert_close(where.index[on], full.index[on])
        torch.testing.assert_close(where.lateral[on], full.lateral[on])
    assert history[-1].off_track.float().mean() < 0.5


def test_full_lap_progress_and_lap_count(tracks, tracker):
    track_id = torch.arange(tracks.n_tracks)
    s0 = torch.zeros(tracks.n_tracks, dtype=F64)
    steps = math.ceil(1.1 * tracks.length.max().item() / CAR.step_length)
    _, history = drive(tracker, track_id, s0, steps)
    assert not any(w.off_track.any() for w in history)
    laps = tracker.laps(history[-1])
    assert torch.all(laps > 1.0)
    # Holding the centerline, progress grows at nearly the car's speed.
    expected = steps * CAR.step_length / tracks.length[track_id]
    torch.testing.assert_close(laps, expected, rtol=0.01, atol=0)
    progress = torch.stack([w.progress for w in history])
    assert torch.all(progress.diff(dim=0) > 0)


def test_progress_is_continuous_across_the_start_line(tracks, tracker):
    track_id = torch.arange(tracks.n_tracks)
    s0 = tracks.length - 5.0
    _, history = drive(tracker, track_id, s0, 40)
    last = history[-1]
    torch.testing.assert_close(last.progress, torch.full_like(last.progress, 20.0), rtol=0, atol=0.3)
    snapped = torch.remainder(torch.round(s0 / tracks.ds) * tracks.ds, tracks.length)
    assert_same_s(last.s, snapped + last.progress, tracks.length, atol=1e-6)
    assert torch.all(last.index < tracks.n_points)


def test_driving_backward_gives_negative_progress(tracks, tracker):
    track_id = torch.arange(tracks.n_tracks)
    pos, heading = tracker.pose_at(track_id, torch.full((tracks.n_tracks,), 3.0, dtype=F64), 0.0, math.pi)
    car = initial_state(pos, heading, CAR)
    where = tracker.locate(track_id, car.pos, car.heading)
    assert torch.all(where.heading_error.abs() > math.pi - 1e-9)
    for _ in range(8):
        car = step(car, torch.zeros(tracks.n_tracks, dtype=F64), CAR)
        where = tracker.update(where, car.pos, car.heading)
    # 4 m driven straight; measured along a curving centerline it is a little more or less.
    assert torch.all((where.progress < -3.5) & (where.progress > -4.5))
    assert torch.all(tracker.laps(where) < 0)


def test_straight_driving_leaves_the_track(track_set, tracks, tracker):
    """Driving straight from the tightest turn crosses the outer edge."""
    k = 0
    track = track_set[k]
    apex = int(np.argmax(np.abs(track.curvature)))
    track_id = torch.tensor([k])
    pos, heading = tracker.pose_at(track_id, torch.tensor([apex * track.ds], dtype=F64))
    car = initial_state(pos, heading, CAR)
    where = tracker.locate(track_id, car.pos, car.heading)
    for i in range(100):
        car = step(car, torch.zeros(1, dtype=F64), CAR)
        where = tracker.update(where, car.pos, car.heading)
        if where.off_track.item():
            break
    assert where.off_track.item()
    # Outside of a left turn is to the right, and vice versa.
    assert np.sign(where.lateral.item()) == -np.sign(track.curvature[apex])
    assert i < 40


def test_window_covers_inside_edge_of_tightest_turn(tracks, tracker):
    kappa = tracks.curvature.abs().amax().item()
    half = tracks.width[0].item() / 2
    needed = CAR.step_length / (1 - kappa * half) / tracks.ds.min().item()
    assert tracker.window >= needed


def test_float32_and_device_follow_tracks(track_set):
    tracks32 = TrackTensors.from_track_set(track_set, dtype=torch.float32)
    tracker32 = Tracker(tracks32, CAR.step_length)
    track_id = torch.arange(tracks32.n_tracks)
    pos, heading = tracker32.pose_at(track_id, torch.full((tracks32.n_tracks,), 10.0), 1.0)
    where = tracker32.locate(track_id, pos, heading)
    assert where.lateral.dtype == torch.float32
    torch.testing.assert_close(where.lateral, torch.ones_like(where.lateral), rtol=0, atol=1e-4)
