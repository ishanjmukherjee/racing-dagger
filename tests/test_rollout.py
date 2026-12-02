import math

import pytest
import torch

from racing_dagger.car import CarConfig
from racing_dagger.expert import run_laps
from racing_dagger.rollout import (
    Dataset,
    ObsConfig,
    RacingEnv,
    StartConfig,
    _where,
    collect,
    ray_balance_policy,
    rollout,
    sample_starts,
)
from racing_dagger.tracking import TrackTensors
from racing_dagger.tracks import TrackConfig, generate_split

F64 = torch.float64


@pytest.fixture(scope="module")
def track_set():
    return generate_split("train", 6, 0, TrackConfig())[0]


def make_env(track_set, noise=0.0, obs=ObsConfig()):
    tracks = TrackTensors.from_track_set(track_set, dtype=F64)
    return RacingEnv(tracks, car=CarConfig(steer_noise=noise), obs=obs)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def full_left(obs):
    return torch.ones(obs.shape[0], dtype=obs.dtype)


def test_expert_rollout_matches_run_laps(track_set):
    env = make_env(track_set, noise=0.9)
    track_id = torch.arange(env.tracks.n_tracks).repeat(4)
    s = torch.zeros(len(track_id), dtype=F64)
    laps = 1.0
    ours = rollout(env, None, track_id, s, max_steps=env.steps_for_laps(laps, track_id), max_laps=laps, generator=gen())
    theirs, _ = run_laps(env.expert, env.tracker, env.car_config, track_id, laps, gen())
    assert ours.crashed.any() and (~ours.crashed).any(), "noise should crash some cars but not all"
    torch.testing.assert_close(ours.crashed, theirs.crashed)
    torch.testing.assert_close(ours.laps, theirs.laps)


def test_observation_layout(track_set):
    env = make_env(track_set, obs=ObsConfig(steer=True, prev_action=True))
    n_rays = env.sensor.config.n_rays
    assert env.obs_dim == n_rays + 2
    track_id, s, lateral, heading = sample_starts(env, 32, StartConfig(1.0, 0.2), gen())
    state = env.reset(track_id, s, lateral, heading)
    state = env.step(state, torch.full((32,), 0.7, dtype=F64))
    state = env.step(state, torch.full((32,), 2.0, dtype=F64))
    obs = env.observe(state)
    rays = env.sensor.read(track_id, state.where.index, state.car.pos, state.car.heading)
    torch.testing.assert_close(obs[:, :n_rays] * env.sensor.config.max_range, rays)
    torch.testing.assert_close(obs[:, n_rays], state.car.steer / env.car_config.max_steer)
    # The previous action is the executed command, clipped to [-1, 1].
    torch.testing.assert_close(obs[:, n_rays + 1], torch.ones(32, dtype=F64))
    assert make_env(track_set, obs=ObsConfig(steer=False)).obs_dim == n_rays


def test_labels_are_expert_actions_at_learner_states(track_set):
    env = make_env(track_set, noise=0.3)
    track_id, s, lateral, heading = sample_starts(env, 16, generator=gen())
    policy = ray_balance_policy(env)
    result = rollout(env, policy, track_id, s, lateral, heading, max_steps=200, generator=gen(1), record_labels=True)
    assert result.label.shape[0] > 50
    # Replaying the executed actions from the same start and noise reproduces
    # the states, and every recorded label is the expert's action there.
    g = gen(1)
    state = env.reset(track_id, s, lateral, heading, g)
    for t in range(result.label.shape[0]):
        active = result.active[t]
        torch.testing.assert_close(result.obs[t][active], env.observe(state)[active])
        torch.testing.assert_close(result.label[t][active], env.expert_action(state)[active])
        state = _where(active, env.step(state, result.action[t], g), state)


def test_learner_drives_and_is_scored(track_set):
    env = make_env(track_set)
    policy = ray_balance_policy(env)
    track_id, s, lateral, heading = sample_starts(env, 64, generator=gen())
    result = rollout(env, policy, track_id, s, lateral, heading, max_steps=300, record_labels=True)
    active = result.active
    torch.testing.assert_close(result.action[active], policy(result.obs[active]))
    sq = ((result.action - result.label).square() * active).sum(0)
    torch.testing.assert_close(result.sq_error, sq)
    assert result.learner_mse == pytest.approx((sq.sum() / active.sum()).item())


def test_beta_mixes_expert_and_learner(track_set):
    env = make_env(track_set, noise=0.3)
    policy = ray_balance_policy(env)
    track_id, s, lateral, heading = sample_starts(env, 256, generator=gen())

    def run(beta, seed=3):
        return rollout(
            env, policy, track_id, s, lateral, heading, max_steps=100, beta=beta, generator=gen(seed), record_labels=True
        )

    expert = rollout(env, None, track_id, s, lateral, heading, max_steps=100, generator=gen(3), record_labels=True)
    pure_expert = run(1.0)
    torch.testing.assert_close(pure_expert.action, expert.action)
    torch.testing.assert_close(pure_expert.action, pure_expert.label)
    assert pure_expert.sq_error.sum() > 0, "the learner is scored even when the expert drives"

    mixed = run(0.5)
    active = mixed.active
    learner = policy(mixed.obs[active])
    took_expert = (mixed.action[active] == mixed.label[active]) & (mixed.action[active] != learner)
    took_learner = (mixed.action[active] == learner) & (mixed.action[active] != mixed.label[active])
    fraction = took_expert.sum() / (took_expert.sum() + took_learner.sum())
    assert 0.45 < fraction.item() < 0.55
    with pytest.raises(ValueError):
        rollout(env, None, track_id, s, max_steps=1, beta=0.5)


def test_crashed_cars_stop_and_record_nothing(track_set):
    env = make_env(track_set)
    track_id, s, lateral, heading = sample_starts(env, 20, generator=gen())
    result = rollout(env, full_left, track_id, s, lateral, heading, max_steps=400, record_labels=True, record_path=True)
    assert result.crashed.all(), "full lock should leave every track"
    torch.testing.assert_close(result.steps, result.crash_step)
    torch.testing.assert_close(result.active.sum(0), result.steps)
    for i in range(20):
        k = int(result.crash_step[i])
        assert torch.all(result.pos[k:, i] == result.pos[k, i]), "position frozen after the crash"
    data = result.labeled()
    assert len(data) == result.env_steps == len(data.obs)


def test_labeled_is_car_major_with_cars_as_episodes(track_set):
    env = make_env(track_set)
    track_id, s, lateral, heading = sample_starts(env, 5, generator=gen())
    result = rollout(env, full_left, track_id, s, lateral, heading, max_steps=400, record_labels=True)
    data = result.labeled()
    first = int(result.steps[0])
    torch.testing.assert_close(data.label[:first], result.label[:first, 0])
    torch.testing.assert_close(torch.bincount(data.episode, minlength=5), result.steps)


def test_concat_keeps_episodes_apart():
    def part(episodes):
        e = torch.tensor(episodes)
        return Dataset(torch.zeros(len(e), 3), torch.zeros(len(e)), e)

    joined = Dataset.concat([part([0, 0, 1]), part([]), part([0, 2, 2])])
    assert joined.episode.tolist() == [0, 0, 1, 2, 4, 4]
    assert joined.n_episodes == 4


def test_max_laps_stops_cars(track_set):
    env = make_env(track_set)
    track_id = torch.arange(env.tracks.n_tracks)
    s = torch.zeros(len(track_id), dtype=F64)
    result = rollout(env, None, track_id, s, max_steps=env.steps_for_laps(0.5, track_id), max_laps=0.5)
    assert not result.crashed.any()
    assert torch.all(result.laps >= 0.5)
    assert torch.all(result.laps < 0.5 + 2 * env.car_config.step_length / env.tracks.length[track_id])


def test_collect_returns_exactly_n_labels(track_set):
    env = make_env(track_set, noise=0.2)
    expert = collect(env, 1234, horizon=100, batch_size=4, generator=gen())
    assert len(expert.data) == 1234 and expert.data.obs.shape == (1234, env.obs_dim)
    assert expert.n_rollouts == 13 and expert.env_steps == 1300
    assert math.isnan(expert.learner_mse)
    # One episode per rollout, contiguous, at most a horizon long; the last is cut short.
    assert expert.data.n_episodes == 13
    assert torch.all(expert.data.episode.diff() >= 0)
    counts = torch.bincount(expert.data.episode)
    assert counts[:-1].tolist() == [100] * 12 and counts[-1] == 34

    crashing = collect(env, 1000, horizon=400, policy=full_left, generator=gen())
    assert len(crashing.data) == 1000
    assert crashing.n_crashed == crashing.n_rollouts > 1000 / 400
    assert crashing.env_steps >= 1000 and crashing.learner_mse > 0


def test_sample_starts_stay_inside(track_set):
    env = make_env(track_set)
    track_id, s, lateral, heading = sample_starts(env, 5000, StartConfig(lateral=100.0, heading=0.3), gen())
    assert torch.all((s >= 0) & (s < env.tracks.length[track_id]))
    assert lateral.abs().max() <= env.tracks.width.max() / 4
    assert heading.abs().max() <= 0.3
    assert set(track_id.tolist()) == set(range(env.tracks.n_tracks))
    only = torch.tensor([2, 4])
    picked, *_ = sample_starts(env, 200, generator=gen(), track_ids=only)
    assert set(picked.tolist()) == {2, 4}


def test_per_step_disagreement_adds_up_to_per_car_totals(track_set):
    env = make_env(track_set, noise=0.2)
    policy = ray_balance_policy(env)
    track_id, s, lateral, heading = sample_starts(env, 40, generator=gen())
    result = rollout(env, policy, track_id, s, lateral, heading, max_steps=300, generator=gen(1))
    torch.testing.assert_close(result.step_sq_error.sum(), result.sq_error.sum())
    assert result.step_active.sum().item() == result.env_steps
    assert torch.all(result.step_active.diff() <= 0), "cars only ever stop"
    expert = rollout(env, None, track_id, s, max_steps=50)
    assert expert.step_sq_error is None
