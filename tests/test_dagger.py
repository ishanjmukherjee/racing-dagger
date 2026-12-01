import math

import pytest
import torch

from racing_dagger.car import CarConfig
from racing_dagger.dagger import dagger, split_evenly
from racing_dagger.policy import PolicyConfig
from racing_dagger.rollout import RacingEnv, collect
from racing_dagger.tracking import TrackTensors
from racing_dagger.tracks import TrackConfig, generate_split
from racing_dagger.train import TrainConfig, train

# Short training keeps these tests fast; the recipe itself is tested elsewhere.
QUICK = TrainConfig(max_steps=300, min_steps=0, eval_every=100, patience=2)
SMALL = PolicyConfig(width=16, depth=1)


@pytest.fixture(scope="module")
def env():
    tracks = TrackTensors.from_track_set(generate_split("train", 6, 0, TrackConfig(width=3.0))[0])
    return RacingEnv(tracks, car=CarConfig())


def test_split_evenly():
    assert split_evenly(3000, 10) == [300] * 10
    assert split_evenly(3005, 10) == [301] * 5 + [300] * 5
    assert sum(split_evenly(12_345, 7)) == 12_345
    with pytest.raises(ValueError):
        split_evenly(5, 10)


def test_one_round_is_behavior_cloning(env):
    run = dagger(env, 600, rounds=1, horizon=50, policy_config=SMALL, train_config=QUICK,
                 generator=torch.Generator().manual_seed(3))
    data = collect(env, 600, 50, generator=torch.Generator().manual_seed(3)).data
    bc = train(data, SMALL, QUICK)
    torch.testing.assert_close(run.data.obs, data.obs)
    torch.testing.assert_close(run.data.label, data.label)
    assert run.final_train.val_mse == bc.val_mse
    obs = torch.rand(32, env.obs_dim)
    torch.testing.assert_close(run.policy(obs), bc.policy(obs))


def test_rounds_spend_exactly_the_budget(env):
    run = dagger(env, 1003, rounds=4, horizon=50, policy_config=SMALL, train_config=QUICK,
                 generator=torch.Generator().manual_seed(0))
    sizes = [r["n_labels"] for r in run.rounds]
    assert sizes == split_evenly(1003, 4) and len(run.data) == 1003
    assert [r["driver"] for r in run.rounds] == ["expert", "learner", "learner", "learner"]
    # The learner is scored against the expert on every round it drives.
    assert math.isnan(run.rounds[0]["learner_state_mse"])
    assert all(r["learner_state_mse"] >= 0 for r in run.rounds[1:])
    # Each round trains on everything so far.
    seen = [r["train"]["n_train"] + r["train"]["n_val"] for r in run.rounds]
    assert seen == [sum(sizes[: i + 1]) for i in range(4)]
    assert run.env_steps == sum(r["env_steps"] for r in run.rounds) >= 1003


def test_rollouts_from_different_rounds_never_share_an_id(env):
    run = dagger(env, 800, rounds=4, horizon=50, policy_config=SMALL, train_config=QUICK,
                 generator=torch.Generator().manual_seed(1))
    # Labels are stored round by round, so ids must keep increasing across round boundaries.
    sizes = [r["n_labels"] for r in run.rounds]
    bounds = torch.tensor(sizes).cumsum(0)[:-1]
    ep = run.data.episode
    for b in bounds.tolist():
        assert ep[b] > ep[:b].max()


def test_later_rounds_label_the_learners_states(env):
    # A barely trained learner drives badly, so its rollouts crash and are cut short,
    # unlike the expert's.
    run = dagger(env, 1000, rounds=2, horizon=200, policy_config=SMALL,
                 train_config=TrainConfig(max_steps=1, min_steps=0, eval_every=1, patience=1),
                 generator=torch.Generator().manual_seed(2))
    expert_round, learner_round = run.rounds
    assert expert_round["n_crashed"] == 0
    assert learner_round["n_crashed"] > 0
    assert learner_round["n_rollouts"] > expert_round["n_rollouts"]


def test_same_seed_same_result(env):
    def go():
        return dagger(env, 600, rounds=3, horizon=50, policy_config=SMALL, train_config=QUICK,
                      generator=torch.Generator().manual_seed(4))

    a, b = go(), go()
    torch.testing.assert_close(a.data.obs, b.data.obs)
    assert a.final_train.val_mse == b.final_train.val_mse


def test_rounds_shrink_only_when_the_budget_is_too_small():
    from racing_dagger.dagger import rounds_for_budget

    assert rounds_for_budget(100_000, 10, 100) == 10
    assert rounds_for_budget(1000, 10, 100) == 10
    assert rounds_for_budget(500, 10, 100) == 5
    assert rounds_for_budget(300, 10, 100) == 3
    assert rounds_for_budget(200, 10, 100) == 2
    assert rounds_for_budget(50, 10, 100) == 1
