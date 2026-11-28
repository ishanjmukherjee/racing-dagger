import math

import numpy as np
import pytest
import torch

from racing_dagger.car import CarConfig, initial_state, step
from racing_dagger.expert import ExpertConfig, PurePursuitExpert, run_laps
from racing_dagger.tracking import Tracker, TrackTensors
from racing_dagger.tracks import Track, TrackConfig, TrackSet, generate_split

F64 = torch.float64
CAR = CarConfig()


def circle_track(radius=50.0, width=8.0, spacing=0.5) -> Track:
    n = int(round(2 * math.pi * radius / spacing))
    theta = 2 * math.pi * np.arange(n) / n
    return Track(
        control=radius * np.stack([np.cos(theta), np.sin(theta)], axis=1)[::40],
        width=width,
        centerline=radius * np.stack([np.cos(theta), np.sin(theta)], axis=1),
        tangent=np.stack([-np.sin(theta), np.cos(theta)], axis=1),
        normal=-np.stack([np.cos(theta), np.sin(theta)], axis=1),
        curvature=np.full(n, 1 / radius),
        length=2 * math.pi * radius,
    )


def setup(track_list, dtype=F64, car=CAR, config=ExpertConfig()):
    tracks = TrackTensors.from_track_set(TrackSet(track_list, TrackConfig(), "train", 0), dtype=dtype)
    return tracks, Tracker(tracks, car.step_length), PurePursuitExpert(tracks, car, config)


@pytest.fixture(scope="module")
def real():
    return setup(generate_split("train", 6, 0, TrackConfig())[0].tracks)


@pytest.fixture(scope="module")
def circle():
    return setup([circle_track()])


def place(tracker, track_id, s, lateral=0.0, offset=0.0):
    pos, heading = tracker.pose_at(track_id, s, lateral, offset)
    car = initial_state(pos, heading, CAR)
    return car, tracker.locate(track_id, car.pos, car.heading)


def test_holds_a_circle_with_its_curvature(circle):
    tracks, tracker, expert = circle
    n = 16
    track_id = torch.zeros(n, dtype=torch.long)
    car, where = place(tracker, track_id, torch.linspace(0, 300, n, dtype=F64))
    expected = math.atan(CAR.wheelbase / 50.0) / CAR.max_steer
    # The goal is interpolated on a chord, a sagitta inside the circle.
    torch.testing.assert_close(expert.act(where, car), torch.full((n,), expected, dtype=F64), rtol=0, atol=1e-4)


def test_goal_is_lookahead_ahead_along_the_centerline(circle):
    tracks, tracker, expert = circle
    track_id = torch.zeros(3, dtype=torch.long)
    s = torch.tensor([0.0, 100.0, tracks.length[0].item() - 2.0], dtype=F64)
    car, where = place(tracker, track_id, s, lateral=torch.tensor([0.0, 2.0, -3.0], dtype=F64))
    goal = expert.goal(where)
    angle = (where.s + 6.0) / 50.0
    exact = 50.0 * torch.stack([torch.cos(angle), torch.sin(angle)], dim=1)
    torch.testing.assert_close(goal, exact, rtol=0, atol=1e-3)


def test_steers_back_toward_the_centerline(real):
    tracks, tracker, expert = real
    track_id = torch.arange(tracks.n_tracks).repeat_interleave(7)
    s = torch.full((len(track_id),), 0.0, dtype=F64)
    for k in range(tracks.n_tracks):
        s[7 * k : 7 * k + 7] = 0.3 * tracks.length[k]
    lateral = torch.tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=F64).repeat(tracks.n_tracks)
    car, where = place(tracker, track_id, s, lateral)
    command = expert.act(where, car).reshape(tracks.n_tracks, 7)
    # Further left of center means more rightward (more negative) steering.
    assert torch.all(command.diff(dim=1) < 0)


def test_steers_against_heading_error(real):
    tracks, tracker, expert = real
    offset = torch.tensor([-0.6, -0.3, 0.0, 0.3, 0.6], dtype=F64)
    track_id = torch.zeros(5, dtype=torch.long)
    car, where = place(tracker, track_id, torch.full((5,), 40.0, dtype=F64), 0.0, offset)
    command = expert.act(where, car)
    assert torch.all(command.diff() < 0)


def test_commands_stay_in_range_from_any_pose(real):
    tracks, tracker, expert = real
    gen = torch.Generator().manual_seed(0)
    n = 500
    track_id = torch.randint(0, tracks.n_tracks, (n,), generator=gen)
    s = torch.rand(n, generator=gen, dtype=F64) * tracks.length[track_id]
    lateral = (torch.rand(n, generator=gen, dtype=F64) - 0.5) * 7.8
    offset = (torch.rand(n, generator=gen, dtype=F64) - 0.5) * 2 * math.pi
    car, where = place(tracker, track_id, s, lateral, offset)
    command = expert.act(where, car)
    assert torch.isfinite(command).all()
    assert command.abs().max() <= 1.0


def test_labels_change_smoothly_along_the_track(real):
    """Interpolating the goal keeps labels from jumping as the car crosses centerline points."""
    tracks, tracker, expert = real
    k = 0
    n = 2000
    track_id = torch.zeros(n, dtype=torch.long)
    idx = torch.linspace(0, 200, n, dtype=F64)  # 100 m in 5 cm steps
    i = torch.floor(idx).long()
    frac = (idx - i)[:, None]
    pos = (1 - frac) * tracks.centerline[k, i] + frac * tracks.centerline[k, i + 1]
    tangent = (1 - frac) * tracks.tangent[k, i] + frac * tracks.tangent[k, i + 1]
    heading = torch.atan2(tangent[:, 1], tangent[:, 0])
    car = initial_state(pos, heading, CAR)
    where = tracker.locate(track_id, pos, heading)

    goal_step = torch.linalg.norm(expert.goal(where).diff(dim=0), dim=1)
    assert goal_step.max() < 0.06
    assert expert.act(where, car).diff().abs().max() < 0.01


def test_completes_laps_without_noise(real):
    tracks, tracker, expert = real
    result, _ = run_laps(expert, tracker, CAR, torch.arange(tracks.n_tracks), laps=2.0)
    assert not result.crashed.any()
    assert torch.all(result.laps >= 2.0)
    assert result.max_abs_lateral.max() < 2.0


def test_completes_laps_with_moderate_noise(real):
    tracks, _, _ = real
    noisy = CarConfig(steer_noise=0.1)
    tracker = Tracker(tracks, noisy.step_length)
    expert = PurePursuitExpert(tracks, noisy)
    track_id = torch.arange(tracks.n_tracks).repeat(4)
    result, _ = run_laps(expert, tracker, noisy, track_id, laps=1.0, generator=torch.Generator().manual_seed(0))
    assert not result.crashed.any()


def test_recovers_from_off_center_angled_starts(real):
    tracks, tracker, expert = real
    lat = torch.linspace(-2.0, 2.0, 5, dtype=F64)
    off = torch.deg2rad(torch.linspace(-20.0, 20.0, 5, dtype=F64))
    L, O = torch.meshgrid(lat, off, indexing="ij")
    L, O = L.flatten(), O.flatten()
    k = tracks.n_tracks
    track_id = torch.arange(k).repeat_interleave(len(L) * 4)
    fractions = torch.tensor([0.0, 0.25, 0.5, 0.75], dtype=F64).repeat_interleave(len(L)).repeat(k)
    s = fractions * tracks.length[track_id]
    car, where = place(tracker, track_id, s, L.repeat(4 * k), O.repeat(4 * k))
    crashed = where.off_track.clone()
    for _ in range(int(3.0 / CAR.dt)):
        car = step(car, expert.act(where, car), CAR)
        where = tracker.update(where, car.pos, car.heading)
        crashed |= where.off_track
    assert not crashed.any()


def test_run_laps_stops_crashed_cars():
    track_list = generate_split("train", 2, 0, TrackConfig())[0].tracks
    wild = CarConfig(steer_noise=0.8, noise_corr=0.95)
    tracks, tracker, expert = setup(track_list, car=wild)
    result, path = run_laps(
        expert, tracker, wild, torch.tensor([0, 1, 0, 1]), laps=1.0,
        generator=torch.Generator().manual_seed(0), record=True,
    )
    assert result.crashed.any()
    stopped = torch.nonzero(result.crashed).flatten()
    for j in stopped.tolist():
        # From the first off-track position on, the car stays where it crashed.
        ids = torch.full((len(path),), [0, 1, 0, 1][j], dtype=torch.long)
        off = tracker.locate(ids, path[:, j], torch.zeros(len(path), dtype=F64)).off_track
        first = int(torch.nonzero(off)[0])
        after = path[first:, j]
        torch.testing.assert_close(after, after[:1].expand_as(after), rtol=0, atol=0)
        assert result.laps[j] < 1.0
    assert torch.all(result.max_abs_lateral[stopped] > tracks.width[0] / 2)


def test_batch_rows_are_independent(real):
    tracks, tracker, expert = real
    track_id = torch.arange(tracks.n_tracks)
    car, where = place(tracker, track_id, 0.6 * tracks.length, 1.3, -0.2)
    batch = expert.act(where, car)
    for i in range(tracks.n_tracks):
        c1, w1 = place(tracker, track_id[i : i + 1], 0.6 * tracks.length[i : i + 1], 1.3, -0.2)
        torch.testing.assert_close(expert.act(w1, c1), batch[i : i + 1], rtol=0, atol=0)


def test_float32_matches_float64():
    track_list = generate_split("train", 3, 0, TrackConfig())[0].tracks
    out = []
    for dtype in (torch.float32, F64):
        tracks, tracker, expert = setup(track_list, dtype=dtype)
        track_id = torch.arange(3).repeat_interleave(10)
        s = torch.linspace(0, 1, 10, dtype=dtype).repeat(3) * tracks.length[track_id]
        car, where = place(tracker, track_id, s, 1.0, 0.1)
        out.append(expert.act(where, car))
    assert out[0].dtype == torch.float32
    assert (out[0].double() - out[1]).abs().max() < 1e-4


def test_config_validation():
    with pytest.raises(ValueError):
        ExpertConfig(lookahead=0.0)
