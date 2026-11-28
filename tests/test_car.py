import math

import pytest
import torch

from racing_dagger.car import CarConfig, CarState, arc_motion, initial_state, rollout, step, wrap_angle
from racing_dagger.tracks import TrackConfig

F64 = torch.float64


def make_state(n: int, config: CarConfig, heading: float = 0.3, generator=None) -> CarState:
    pos = torch.zeros(n, 2, dtype=F64)
    return initial_state(pos, torch.full((n,), heading, dtype=F64), config, generator)


def test_default_car_can_take_every_track_turn():
    assert CarConfig().min_turn_radius < TrackConfig().min_radius


def test_straight_line():
    config = CarConfig()
    state = make_state(3, config)
    xy, heading = rollout(state, torch.zeros(20, 3, dtype=F64), config)
    expected = torch.arange(21, dtype=F64)[:, None] * config.step_length
    direction = torch.tensor([math.cos(0.3), math.sin(0.3)], dtype=F64)
    torch.testing.assert_close(xy[:, 0], expected * direction, rtol=0, atol=1e-12)
    torch.testing.assert_close(heading, torch.full_like(heading, 0.3), rtol=0, atol=1e-12)


@pytest.mark.parametrize("command", [1.0, -1.0, 0.37])
def test_constant_steering_traces_exact_circle(command):
    config = CarConfig(max_steer_rate=None)
    state = make_state(1, config)
    xy, _ = rollout(state, torch.full((400, 1), command, dtype=F64), config)
    radius = config.wheelbase / math.tan(command * config.max_steer)
    left = torch.tensor([-math.sin(0.3), math.cos(0.3)], dtype=F64)
    center = radius * left
    dist = torch.linalg.norm(xy[:, 0] - center, dim=1)
    torch.testing.assert_close(dist, torch.full_like(dist, abs(radius)), rtol=0, atol=1e-9)


def test_arc_motion_matches_fine_euler_integration():
    config = CarConfig()
    gen = torch.Generator().manual_seed(1)
    n = 64
    pos = torch.randn(n, 2, generator=gen, dtype=F64)
    heading = (torch.rand(n, generator=gen, dtype=F64) * 2 - 1) * math.pi
    steer = (torch.rand(n, generator=gen, dtype=F64) * 2 - 1) * config.max_steer
    steer[0] = 0.0
    steer[1] = 1e-9

    exact_pos, exact_heading = arc_motion(pos, heading, steer, config)

    substeps = 20_000
    h = config.dt / substeps
    p, th = pos.clone(), heading.clone()
    rate = config.speed * torch.tan(steer) / config.wheelbase
    for _ in range(substeps):
        mid = th + 0.5 * h * rate
        p = p + config.speed * h * torch.stack([torch.cos(mid), torch.sin(mid)], dim=1)
        th = th + h * rate
    torch.testing.assert_close(exact_pos, p, rtol=0, atol=1e-9)
    torch.testing.assert_close(exact_heading, wrap_angle(th), rtol=0, atol=1e-9)


def test_steering_rate_limit():
    config = CarConfig(max_steer_rate=2.0)
    state = make_state(1, config)
    max_change = config.max_steer_rate * config.dt
    angles = []
    for _ in range(15):
        state = step(state, torch.ones(1, dtype=F64), config)
        angles.append(state.steer.item())
    expected = [min((i + 1) * max_change, config.max_steer) for i in range(15)]
    assert angles == pytest.approx(expected, abs=1e-12)

    state = step(state, -torch.ones(1, dtype=F64), config)
    assert state.steer.item() == pytest.approx(config.max_steer - max_change, abs=1e-12)


def test_commands_are_clipped():
    config = CarConfig()
    state = make_state(1, config)
    a = step(state, torch.tensor([7.0], dtype=F64), config)
    b = step(state, torch.tensor([1.0], dtype=F64), config)
    torch.testing.assert_close(a.pos, b.pos)
    torch.testing.assert_close(a.steer, b.steer)


def test_noise_never_exceeds_steering_limit():
    config = CarConfig(steer_noise=2.0, max_steer_rate=None)
    gen = torch.Generator().manual_seed(0)
    state = make_state(1000, config, generator=gen)
    state = step(state, torch.ones(1000, dtype=F64), config, gen)
    assert state.steer.abs().max().item() <= config.max_steer + 1e-12


def test_heading_stays_wrapped():
    config = CarConfig(max_steer_rate=None)
    state = make_state(1, config, heading=3.0)
    _, heading = rollout(state, torch.ones(500, 1, dtype=F64), config)
    assert heading.min() >= -math.pi and heading.max() < math.pi


def test_batch_rows_are_independent():
    config = CarConfig()
    gen = torch.Generator().manual_seed(2)
    n = 8
    pos = torch.randn(n, 2, generator=gen, dtype=F64)
    heading = torch.rand(n, generator=gen, dtype=F64) * 6 - 3
    actions = torch.rand(30, n, generator=gen, dtype=F64) * 2 - 1
    batch_xy, _ = rollout(initial_state(pos, heading, config), actions, config)
    for i in range(n):
        single = initial_state(pos[i : i + 1], heading[i : i + 1], config)
        xy, _ = rollout(single, actions[:, i : i + 1], config)
        torch.testing.assert_close(xy[:, 0], batch_xy[:, i], rtol=0, atol=1e-12)


def test_noise_is_reproducible_and_off_when_zero():
    noisy = CarConfig(steer_noise=0.3, noise_corr=0.9)
    actions = torch.zeros(50, 4, dtype=F64)

    def run(seed):
        gen = torch.Generator().manual_seed(seed)
        return rollout(make_state(4, noisy, generator=gen), actions, noisy, gen)[0]

    torch.testing.assert_close(run(5), run(5), rtol=0, atol=0)
    assert not torch.allclose(run(5), run(6))

    quiet = CarConfig()
    xy, _ = rollout(make_state(4, quiet), actions, quiet, torch.Generator().manual_seed(5))
    torch.testing.assert_close(xy[:, 0], xy[:, 1], rtol=0, atol=0)


@pytest.mark.parametrize("corr", [0.0, 0.9])
def test_noise_process_statistics(corr):
    config = CarConfig(steer_noise=0.3, noise_corr=corr)
    gen = torch.Generator().manual_seed(3)
    n = 20_000
    state = make_state(n, config, generator=gen)
    samples = [state.noise]
    for _ in range(5):
        state = step(state, torch.zeros(n, dtype=F64), config, gen)
        samples.append(state.noise)
    noise = torch.stack(samples)
    assert noise.std().item() == pytest.approx(0.3, rel=0.02)
    lag1 = torch.mean(noise[1:] * noise[:-1]).item() / 0.3**2
    assert lag1 == pytest.approx(corr, abs=0.02)


def test_float32_tracks_float64():
    config = CarConfig()
    gen = torch.Generator().manual_seed(4)
    actions = torch.rand(200, 16, generator=gen, dtype=F64) * 2 - 1
    s64 = initial_state(torch.zeros(16, 2, dtype=F64), torch.zeros(16, dtype=F64), config)
    s32 = initial_state(torch.zeros(16, 2), torch.zeros(16), config)
    xy64, _ = rollout(s64, actions, config)
    xy32, _ = rollout(s32, actions.float(), config)
    assert xy32.dtype == torch.float32
    assert (xy32.double() - xy64).abs().max().item() < 1e-3


def test_config_validation():
    with pytest.raises(ValueError):
        CarConfig(max_steer=2.0)
    with pytest.raises(ValueError):
        CarConfig(noise_corr=1.0)
    with pytest.raises(ValueError):
        CarConfig(steer_noise=-0.1)
