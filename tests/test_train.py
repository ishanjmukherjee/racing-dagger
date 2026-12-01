import math
from pathlib import Path

import pytest
import torch

from racing_dagger.policy import MLPPolicy, PolicyConfig
from racing_dagger.rollout import Dataset
from racing_dagger.train import TrainConfig, clipped_mse, split_by_episode, train


def synthetic(n_episodes=40, per_episode=50, obs_dim=10, seed=0):
    """A smooth target in [-1, 1] of random observations, grouped into episodes."""
    g = torch.Generator().manual_seed(seed)
    n = n_episodes * per_episode
    obs = torch.rand(n, obs_dim, generator=g)
    w = torch.randn(obs_dim, generator=g)
    label = torch.tanh(2 * torch.sin(3 * obs @ w))
    episode = torch.arange(n_episodes).repeat_interleave(per_episode)
    return Dataset(obs, label, episode)


@pytest.mark.parametrize("depth", [0, 1, 3])
def test_param_count_and_output_shape(depth):
    config = PolicyConfig(width=32, depth=depth)
    policy = MLPPolicy(11, config)
    assert policy.n_params == config.n_params(11)
    out = policy(torch.rand(7, 11, dtype=torch.float64))
    assert out.shape == (7,) and out.dtype == torch.float32


def test_linear_policy_has_no_hidden_layer():
    policy = MLPPolicy(10, PolicyConfig(depth=0))
    assert len(policy.net) == 1 and policy.n_params == 11


def test_save_and_load_round_trip(tmp_path):
    policy = MLPPolicy(10, PolicyConfig(width=16, depth=2, activation="tanh"))
    policy.save(tmp_path / "p.pt")
    loaded = MLPPolicy.load(tmp_path / "p.pt")
    x = torch.rand(5, 10)
    torch.testing.assert_close(loaded(x), policy(x))
    assert loaded.config == policy.config


def test_split_holds_out_whole_episodes():
    data = synthetic(n_episodes=40)
    train_set, val_set = split_by_episode(data, 0.1, torch.Generator().manual_seed(0))
    assert val_set.n_episodes == 4 and train_set.n_episodes == 36
    assert not set(train_set.episode.tolist()) & set(val_set.episode.tolist())
    assert len(train_set) + len(val_set) == len(data)
    again, _ = split_by_episode(data, 0.1, torch.Generator().manual_seed(0))
    torch.testing.assert_close(again.episode, train_set.episode)


def test_split_needs_two_episodes():
    tiny = synthetic(n_episodes=2)
    train_set, val_set = split_by_episode(tiny, 0.1, torch.Generator().manual_seed(0))
    assert train_set.n_episodes == val_set.n_episodes == 1
    with pytest.raises(ValueError):
        split_by_episode(synthetic(n_episodes=1), 0.1, torch.Generator().manual_seed(0))


def test_clipped_mse_clips_like_rollout():
    policy = MLPPolicy(3, PolicyConfig(depth=0))
    with torch.no_grad():
        policy.net[0].weight.zero_()
        policy.net[0].bias.fill_(5.0)
    data = Dataset(torch.zeros(4, 3), torch.tensor([1.0, 0.0, -1.0, 0.5]), torch.arange(4))
    assert clipped_mse(policy, data) == pytest.approx((0 + 1 + 4 + 0.25) / 4)


def test_overfits_a_small_dataset():
    data = synthetic(n_episodes=10, per_episode=30)
    config = TrainConfig(max_steps=4000, min_steps=4000, eval_every=4000, lr=3e-3)
    result = train(data, PolicyConfig(width=128, depth=2), config)
    assert result.train_mse < 2e-3, result.train_mse
    assert result.steps == 4000


def test_returns_the_best_checkpoint_and_is_deterministic():
    data = synthetic()
    config = TrainConfig(max_steps=3000, min_steps=0, eval_every=100, patience=5)
    a = train(data, PolicyConfig(width=32), config)
    b = train(data, PolicyConfig(width=32), config)
    vals = [h["val_mse"] for h in a.history]
    assert a.val_mse == min(vals)
    assert a.best_step == a.history[vals.index(min(vals))]["step"]
    _, val_set = split_by_episode(data, config.val_fraction, torch.Generator().manual_seed(config.seed))
    assert clipped_mse(a.policy, val_set) == pytest.approx(a.val_mse)
    assert a.val_mse == b.val_mse and a.steps == b.steps


def test_early_stopping_waits_for_min_steps_then_patience():
    # Labels that are pure noise: validation error stops improving early.
    g = torch.Generator().manual_seed(1)
    data = Dataset(torch.rand(2000, 5, generator=g), torch.rand(2000, generator=g) * 2 - 1, torch.arange(2000) // 50)
    config = TrainConfig(max_steps=50_000, min_steps=3000, eval_every=50, patience=5)
    result = train(data, PolicyConfig(width=64), config)
    assert result.steps < 50_000
    # It stops at the first evaluation that is both 5 evaluations past the
    # best one and at or beyond min_steps.
    assert result.steps == max(result.best_step + 5 * 50, 3000)
    assert result.history[-1]["step"] == result.steps
    assert not math.isnan(result.val_mse)


def test_learning_rate_follows_a_cosine_to_zero_at_max_steps():
    data = synthetic(n_episodes=10, per_episode=30)
    config = TrainConfig(max_steps=2000, min_steps=2000, eval_every=100, lr=1e-3)
    result = train(data, PolicyConfig(width=16), config)
    assert result.steps == 2000
    lrs = [h["lr"] for h in result.history]
    assert lrs[0] == 1e-3 and lrs[-1] < 1e-9
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))
    assert lrs[len(lrs) // 2] == pytest.approx(0.5e-3, rel=0.02)


def test_driving_selector_picks_the_highest_scoring_checkpoint():
    data = synthetic()
    calls = []

    def selector(policy):
        calls.append(None)
        return 5.0 if len(calls) == 2 else 1.0

    config = TrainConfig(max_steps=3000, min_steps=3000, eval_every=500, select_every=1000)
    result = train(data, PolicyConfig(width=16), config, selector=selector)
    scored = {h["step"]: h["drive_score"] for h in result.history if "drive_score" in h}
    assert sorted(scored)[:3] == [1000, 2000, 3000]
    assert result.selection == "driving" and result.best_step == 2000 and result.drive_score == 5.0
    assert result.val_mse == next(h["val_mse"] for h in result.history if h["step"] == 2000)


def test_driving_ties_go_to_lower_validation_error():
    data = synthetic()
    config = TrainConfig(max_steps=3000, min_steps=3000, eval_every=500, select_every=1000)
    result = train(data, PolicyConfig(width=16), config, selector=lambda policy: 7.0)
    scored = [h for h in result.history if "drive_score" in h]
    assert result.val_mse == min(h["val_mse"] for h in scored)
    # The lowest-validation checkpoint is always among those scored.
    assert result.val_best_step in {h["step"] for h in scored}


def test_without_a_selector_nothing_changes():
    data = synthetic()
    result = train(data, PolicyConfig(width=16), TrainConfig(max_steps=1000, min_steps=1000, eval_every=250))
    assert result.selection == "validation" and math.isnan(result.drive_score)
    assert result.best_step == result.val_best_step


def test_noise_applies_to_collection_only(tmp_path):
    from racing_dagger.train import make_envs

    collect_env, select_env, test_env = make_envs(Path("data/tracks_w2"), 0.3, 0.0)
    assert collect_env.car_config.steer_noise == 0.3
    assert select_env.car_config.steer_noise == 0.0 and test_env.car_config.steer_noise == 0.0
    assert select_env.tracks.n_tracks == collect_env.tracks.n_tracks
    same, same_select, _ = make_envs(Path("data/tracks_w2"), 0.0, 0.0)
    assert same_select is same
