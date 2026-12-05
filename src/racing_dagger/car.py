"""Batched constant-speed car physics.

The car is a kinematic bicycle referenced at the rear axle. It drives at a
fixed speed, and the only control is steering:

    dx/dt = v cos(theta),  dy/dt = v sin(theta),  dtheta/dt = v tan(delta) / L

The policy outputs a normalized steering command in [-1, 1]. Each step

1. the command is clipped to [-1, 1],
2. steering noise is added and the result clipped again, so the executed
   angle never exceeds ``max_steer``,
3. the steering angle moves toward that target by at most
   ``max_steer_rate * dt``, and
4. the car follows the circular arc that the new angle defines for ``dt``.

Holding the angle fixed over the step makes the motion an exact arc, so the
update has no integration error and no dependence on ``dt`` beyond the
zero-order hold on steering.

Steering noise is an AR(1) process in command units with stationary standard
deviation ``steer_noise`` and lag-one correlation ``noise_corr``. Heading
integrates the noise, so even white noise (``noise_corr = 0``) makes the car
wander, and correlated noise of the same size pushes it much further to one
side. Either way the expert's own data comes to include off-centerline
states.

All functions work on any batch size, device and floating dtype.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class CarConfig:
    """Car parameters. Lengths in meters, angles in radians, times in seconds."""

    speed: float = 10.0
    wheelbase: float = 2.5
    max_steer: float = 0.5
    max_steer_rate: float | None = 3.0
    dt: float = 0.05
    steer_noise: float = 0.0
    noise_corr: float = 0.0

    def __post_init__(self) -> None:
        if self.speed <= 0 or self.wheelbase <= 0 or self.dt <= 0:
            raise ValueError("speed, wheelbase and dt must be positive")
        if not 0 < self.max_steer < math.pi / 2:
            raise ValueError("max_steer must be in (0, pi/2)")
        if self.max_steer_rate is not None and self.max_steer_rate <= 0:
            raise ValueError("max_steer_rate must be positive, or None for no limit")
        if self.steer_noise < 0:
            raise ValueError("steer_noise must be non-negative")
        if not 0 <= self.noise_corr < 1:
            raise ValueError("noise_corr must be in [0, 1)")

    @property
    def min_turn_radius(self) -> float:
        """Radius of the rear-axle path at full lock."""
        return self.wheelbase / math.tan(self.max_steer)

    @property
    def step_length(self) -> float:
        return self.speed * self.dt


@dataclass(frozen=True)
class CarState:
    """State of a batch of ``B`` cars.

    ``pos`` is ``(B, 2)``; ``heading``, ``steer`` and ``noise`` are ``(B,)``.
    ``heading`` is in [-pi, pi). ``steer`` is the current wheel angle in
    radians. ``noise`` is the current value of the steering-noise process in
    command units.
    """

    pos: torch.Tensor
    heading: torch.Tensor
    steer: torch.Tensor
    noise: torch.Tensor

    @property
    def batch_size(self) -> int:
        return self.heading.shape[0]

    def index(self, i: torch.Tensor | slice | int) -> CarState:
        return CarState(self.pos[i], self.heading[i], self.steer[i], self.noise[i])


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """Map angles to [-pi, pi)."""
    return torch.remainder(angle + math.pi, 2 * math.pi) - math.pi


def initial_state(
    pos: torch.Tensor,
    heading: torch.Tensor,
    config: CarConfig,
    generator: torch.Generator | None = None,
) -> CarState:
    """Cars at the given poses with their wheels pointing straight ahead.

    The noise process starts from its stationary distribution, so the first
    steps are as noisy as later ones.
    """
    heading = wrap_angle(heading)
    noise = _stationary_noise(heading, config, generator)
    return CarState(pos=pos, heading=heading, steer=torch.zeros_like(heading), noise=noise)


def step(
    state: CarState,
    action: torch.Tensor,
    config: CarConfig,
    generator: torch.Generator | None = None,
) -> CarState:
    """Advance every car by ``config.dt`` under normalized steering ``action``, shape ``(B,)``."""
    command = action.clamp(-1.0, 1.0)
    noise = _advance_noise(state.noise, config, generator)
    target = (command + noise).clamp(-1.0, 1.0) * config.max_steer

    if config.max_steer_rate is None:
        steer = target
    else:
        max_change = config.max_steer_rate * config.dt
        steer = state.steer + (target - state.steer).clamp(-max_change, max_change)

    pos, heading = arc_motion(state.pos, state.heading, steer, config)
    return CarState(pos=pos, heading=heading, steer=steer, noise=noise)


def arc_motion(
    pos: torch.Tensor, heading: torch.Tensor, steer: torch.Tensor, config: CarConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact rear-axle motion over ``dt`` at a fixed steering angle.

    The car turns by ``dtheta = v dt tan(steer) / L``. The chord of that arc
    has length ``v dt sinc(dtheta / 2)`` and points along the mean heading,
    which stays well defined as the arc straightens out.
    """
    arc = config.step_length
    dtheta = arc * torch.tan(steer) / config.wheelbase
    # torch.sinc is the normalized sinc, sin(pi x) / (pi x).
    chord = arc * torch.sinc(dtheta / (2 * math.pi))
    mid = heading + 0.5 * dtheta
    delta = torch.stack([torch.cos(mid), torch.sin(mid)], dim=-1) * chord.unsqueeze(-1)
    return pos + delta, wrap_angle(heading + dtheta)


def _stationary_noise(
    like: torch.Tensor, config: CarConfig, generator: torch.Generator | None
) -> torch.Tensor:
    if config.steer_noise == 0:
        return torch.zeros_like(like)
    return config.steer_noise * _randn_like(like, generator)


def _advance_noise(
    noise: torch.Tensor, config: CarConfig, generator: torch.Generator | None
) -> torch.Tensor:
    if config.steer_noise == 0:
        return torch.zeros_like(noise)
    rho = config.noise_corr
    innovation = config.steer_noise * math.sqrt(1 - rho**2) * _randn_like(noise, generator)
    return rho * noise + innovation


def _randn_like(like: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    return torch.randn(like.shape, generator=generator, device=like.device, dtype=like.dtype)


def rollout(
    state: CarState,
    actions: torch.Tensor,
    config: CarConfig,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply ``actions`` of shape ``(T, B)`` open loop.

    Returns positions ``(T + 1, B, 2)`` and headings ``(T + 1, B)``, including
    the initial state.
    """
    positions, headings = [state.pos], [state.heading]
    for action in actions:
        state = step(state, action, config, generator)
        positions.append(state.pos)
        headings.append(state.heading)
    return torch.stack(positions), torch.stack(headings)


def main(argv: list[str] | None = None) -> None:
    """Plot constant-steering arcs on a track and the spread of drift under steering noise."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from racing_dagger import plotstyle
    from racing_dagger.tracks import load_split
    from racing_dagger.viz import draw_track

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--tracks", type=Path, default=Path("data/tracks/train.npz"))
    parser.add_argument("--track", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/car_demo.png"))
    args = parser.parse_args(argv)

    torch.set_default_dtype(torch.float64)
    config = CarConfig()
    track = load_split(args.tracks)[args.track]
    plotstyle.setup()
    fig = plt.figure(figsize=(plotstyle.WIDTH, 4.7), facecolor=plotstyle.SURFACE, layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[0.88, 2.12])
    axes = [left.subplots(), *right.subplots(1, 2)]

    # Constant commands from the start line, 3 s each.
    commands = torch.tensor([-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0])
    start = torch.tensor(track.centerline[0]).expand(len(commands), 2)
    heading = torch.full((len(commands),), math.atan2(track.tangent[0, 1], track.tangent[0, 0]))
    steps = int(3.0 / config.dt)
    xy, _ = rollout(initial_state(start, heading, config), commands.expand(steps, -1), config)
    ax = axes[0]
    draw_track(ax, track, color_curvature=False)
    colors = plt.cm.coolwarm((commands.numpy() + 1) / 2)
    for i, a in enumerate(commands.tolist()):
        ax.plot(xy[:, i, 0], xy[:, i, 1], color=colors[i], lw=1.2, label=f"{a:+.1f}")
    span = config.step_length * steps * 0.6
    ax.set_xlim(track.centerline[0, 0] - span, track.centerline[0, 0] + span)
    ax.set_ylim(track.centerline[0, 1] - span, track.centerline[0, 1] + span)
    ax.legend(title="command", loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, handlelength=1.2,
              columnspacing=0.8, frameon=False)
    ax.set_title(
        f"Constant steering for 3 s\non train[{args.track}], v = {config.speed:g} m/s,\n"
        f"full-lock radius {config.min_turn_radius:.1f} m"
    )

    # Straight-ahead command under noise, 64 cars for 5 s.
    n_cars, steps = 64, int(5.0 / config.dt)
    for ax, corr in zip(axes[1:], (0.0, 0.95)):
        noisy = CarConfig(steer_noise=0.3, noise_corr=corr)
        gen = torch.Generator().manual_seed(0)
        s0 = initial_state(torch.zeros(n_cars, 2), torch.zeros(n_cars), noisy, gen)
        xy, _ = rollout(s0, torch.zeros(steps, n_cars), noisy, gen)
        ax.plot(xy[:, :, 0], xy[:, :, 1], color="C0", lw=0.5, alpha=0.5)
        for offset in (-0.5 * track.width, 0.5 * track.width):
            ax.axhline(offset, color="0.2", lw=0.8)
        spread = xy[-1, :, 1].std().item()
        ax.set_title(f"correlation {corr:g}\nlateral spread after 5 s: {spread:.1f} m")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal", adjustable="datalim")
    right.suptitle("Command 0, noise std 0.3 (lines: track edges)", fontsize=plotstyle.FONT)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    plotstyle.save(fig, args.out)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
