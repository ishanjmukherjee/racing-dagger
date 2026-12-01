import math

import numpy as np
import pytest
import torch

from racing_dagger.car import CarConfig
from racing_dagger.evaluate import crash_turn_radius, evaluate
from racing_dagger.rollout import RacingEnv
from racing_dagger.tracking import TrackTensors
from racing_dagger.tracks import TrackConfig, generate_split

F64 = torch.float64


@pytest.fixture(scope="module")
def env():
    tracks = TrackTensors.from_track_set(generate_split("train", 6, 0, TrackConfig())[0], dtype=F64)
    return RacingEnv(tracks, car=CarConfig())


def full_left(obs):
    return torch.ones(obs.shape[0], dtype=obs.dtype)


def test_expert_summary_has_no_crashes(env):
    summary, per_car = evaluate(env, None, n_cars=40, laps=0.3, generator=torch.Generator().manual_seed(0))
    assert summary["crash_free"] == 1.0 and summary["crash_free_se"] == 0.0
    assert summary["crash_turn_radius"] is None
    assert math.isnan(summary["learner_state_mse"])
    assert np.all(np.isnan(per_car["crash_turn_radius"]))
    assert summary["distance_p10"] <= summary["distance_median"] <= summary["distance_p90"]


def test_crashing_policy_summary(env):
    summary, per_car = evaluate(env, full_left, n_cars=60, laps=1.0, generator=torch.Generator().manual_seed(0))
    assert summary["crash_free"] == 0.0
    assert per_car["crashed"].all()
    assert np.all(np.isfinite(per_car["crash_turn_radius"]))
    assert summary["crash_turn_radius"]["median"] == pytest.approx(np.median(per_car["crash_turn_radius"]))
    np.testing.assert_allclose(per_car["distance"].mean(), summary["distance_mean"])
    assert np.all(per_car["steps"] == per_car["crash_step"])


def test_standard_error_is_binomial(env):
    def half(obs):
        # Full lock for the first half of the cars, straight ahead for the rest.
        n = obs.shape[0]
        out = torch.zeros(n, dtype=obs.dtype)
        out[: n // 2] = 1.0
        return out

    summary, per_car = evaluate(env, half, n_cars=100, laps=0.05, generator=torch.Generator().manual_seed(0))
    p = summary["crash_free"]
    assert summary["crash_free_se"] == pytest.approx(math.sqrt(p * (1 - p) / 100))


def test_crash_turn_radius_looks_back_over_the_window(env):
    t = env.tracks
    k = 0
    n = int(t.n_points[k])
    curvature = t.curvature[k, :n].abs()
    apex = int(curvature.argmax())
    tight = 1 / curvature[apex].item()
    track_id = torch.tensor([k, k, k])
    # At the apex, 5 m after it (apex inside a 10 m window), and 30 m after it.
    after = [0, int(5 / t.ds[k]), int(30 / t.ds[k])]
    index = torch.tensor([(apex + a) % n for a in after])
    radius = crash_turn_radius(env, track_id, index, window=10.0)
    assert radius[0].item() == pytest.approx(tight)
    assert radius[1].item() == pytest.approx(tight)
    expected = 1 / curvature[[(apex + after[2] - j) % n for j in range(int(10 / t.ds[k]) + 1)]].max().item()
    assert radius[2].item() == pytest.approx(expected)


def test_driving_selector_is_deterministic_and_bounded(env):
    from racing_dagger.evaluate import DrivingSelector

    selector = DrivingSelector(env, torch.tensor([4, 5]), n_cars=16, steps=100)
    assert set(selector.starts[0].tolist()) <= {4, 5}
    # Driving straight ahead covers some distance; full lock crashes almost at once.
    full = selector(lambda obs: torch.zeros(obs.shape[0], dtype=obs.dtype))
    again = selector(lambda obs: torch.zeros(obs.shape[0], dtype=obs.dtype))
    assert full == again
    crash = selector(full_left)
    assert 0 <= crash < full <= selector.max_score + 1e-6


def test_selection_split_holds_out_the_last_tracks(env):
    from racing_dagger.train import selection_split

    usable, selector = selection_split(env, 2, seed=0)
    assert usable.tolist() == [0, 1, 2, 3]
    assert set(selector.starts[0].tolist()) <= {4, 5}
    assert selection_split(env, 0, seed=0) == (None, None)
