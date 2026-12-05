"""Batched rollouts of any policy, and the labeled data they produce.

One loop serves behavior cloning, DAgger and evaluation. Each step, for every
car still driving,

1. the learner's observation is read from the car's sensors,
2. the expert labels the state with the command it would give,
3. the executed command is chosen: the expert's label, the learner's output,
   or, under a mixing probability ``beta``, the expert's label with
   probability ``beta`` independently per car and step, and
4. the car moves under that command and steering noise.

A car stops when it leaves the track or reaches ``max_laps``. Its state is
frozen from then on and nothing after the crash is recorded, so every label
comes from a state that was on the track.

The learner's observation is the ray distances divided by ``max_range``,
optionally followed by the current wheel angle divided by ``max_steer`` and
the previous executed command. Steering is rate-limited, so the wheel angle
is part of the state the learner needs to predict where the car goes next.
The previous command is the action-history feature: during expert rollouts
it is the expert's own command, during learner rollouts the learner's.

Uses of the loop:

* behavior cloning: ``collect`` with no policy drives with the expert,
* a DAgger round: ``collect`` with the learner and ``beta = 0`` drives with
  the learner and keeps the expert's labels of the states it reaches,
* evaluation: ``rollout`` with the learner and no recording returns, per car,
  whether it crashed, how far it got, and the squared error between the
  learner's commands and the expert's labels on the states it visited.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from racing_dagger import car as car_physics
from racing_dagger.car import CarConfig, CarState, initial_state
from racing_dagger.expert import ExpertConfig, PurePursuitExpert
from racing_dagger.sensors import RayConfig, RaySensor
from racing_dagger.tracking import Tracker, TrackPosition, TrackTensors
from racing_dagger.tracks import TrackSet, load_split

Policy = Callable[[torch.Tensor], torch.Tensor]
"""Maps observations ``(B, obs_dim)`` to steering commands ``(B,)`` or ``(B, 1)``."""


@dataclass(frozen=True)
class ObsConfig:
    """Which features follow the ray distances in the learner's observation."""

    steer: bool = True
    prev_action: bool = False


@dataclass(frozen=True)
class StartConfig:
    """Random starting poses: uniform along a uniformly chosen track.

    ``lateral`` and ``heading`` are the largest offsets from the centerline,
    in meters and radians, each drawn uniformly. Zero starts every car on the
    centerline, pointing along it.
    """

    lateral: float = 0.0
    heading: float = 0.0

    def __post_init__(self) -> None:
        if self.lateral < 0 or self.heading < 0:
            raise ValueError("start offsets must be non-negative")


@dataclass(frozen=True)
class EnvState:
    """Cars, where they are on their tracks, and the command each executed last step."""

    car: CarState
    where: TrackPosition
    prev_action: torch.Tensor


class RacingEnv:
    """The car, tracker, ray sensors and expert on one set of tracks."""

    def __init__(
        self,
        tracks: TrackTensors,
        car: CarConfig = CarConfig(),
        rays: RayConfig = RayConfig(),
        expert: ExpertConfig = ExpertConfig(),
        obs: ObsConfig = ObsConfig(),
    ):
        self.tracks = tracks
        self.car_config = car
        self.obs_config = obs
        self.tracker = Tracker(tracks, car.step_length)
        self.sensor = RaySensor(tracks, rays)
        self.expert = PurePursuitExpert(tracks, car, expert)

    @classmethod
    def from_split(
        cls,
        path: Path | str,
        n_tracks: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        **configs,
    ) -> RacingEnv:
        """Environment on the first ``n_tracks`` tracks of a split file, or all of them."""
        track_set = load_split(Path(path))
        if n_tracks is not None:
            track_set = TrackSet(track_set.tracks[:n_tracks], track_set.config, track_set.split, track_set.master_seed)
        return cls(TrackTensors.from_track_set(track_set, device, dtype), **configs)

    @property
    def device(self) -> torch.device:
        return self.tracks.centerline.device

    @property
    def dtype(self) -> torch.dtype:
        return self.tracks.centerline.dtype

    @property
    def obs_dim(self) -> int:
        return self.sensor.config.n_rays + int(self.obs_config.steer) + int(self.obs_config.prev_action)

    def reset(
        self,
        track_id: torch.Tensor,
        s: torch.Tensor,
        lateral: torch.Tensor | float = 0.0,
        heading_offset: torch.Tensor | float = 0.0,
        generator: torch.Generator | None = None,
    ) -> EnvState:
        """Place cars at arc length ``s``, ``lateral`` meters left of the centerline."""
        pos, heading = self.tracker.pose_at(track_id, s, lateral, heading_offset)
        car = initial_state(pos, heading, self.car_config, generator)
        where = self.tracker.locate(track_id, car.pos, car.heading)
        return EnvState(car=car, where=where, prev_action=torch.zeros_like(car.heading))

    def observe(self, state: EnvState) -> torch.Tensor:
        """The learner's observation, ``(B, obs_dim)``."""
        rays = self.sensor.read(state.where.track_id, state.where.index, state.car.pos, state.car.heading)
        features = [rays / self.sensor.config.max_range]
        if self.obs_config.steer:
            features.append((state.car.steer / self.car_config.max_steer)[:, None])
        if self.obs_config.prev_action:
            features.append(state.prev_action[:, None])
        return torch.cat(features, dim=1)

    def expert_action(self, state: EnvState) -> torch.Tensor:
        return self.expert.act(state.where, state.car)

    def step(self, state: EnvState, action: torch.Tensor, generator: torch.Generator | None = None) -> EnvState:
        command = action.clamp(-1.0, 1.0)
        car = car_physics.step(state.car, command, self.car_config, generator)
        where = self.tracker.update(state.where, car.pos, car.heading)
        return EnvState(car=car, where=where, prev_action=command)

    def laps(self, state: EnvState) -> torch.Tensor:
        return self.tracker.laps(state.where)

    def steps_for_laps(self, laps: float, track_id: torch.Tensor) -> int:
        """Enough steps for every car in ``track_id`` to drive ``laps`` laps, with 5% to spare."""
        longest = self.tracks.length[track_id].max().item()
        return math.ceil(1.05 * laps * longest / self.car_config.step_length)


def sample_starts(
    env: RacingEnv,
    n: int,
    config: StartConfig = StartConfig(),
    generator: torch.Generator | None = None,
    track_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random ``track_id, s, lateral, heading_offset`` for ``n`` cars.

    Tracks are drawn uniformly from ``track_ids``, or from every track. A
    lateral offset is capped at a quarter of the width short of the edge.
    """
    device, dtype = env.device, env.dtype
    pool = torch.arange(env.tracks.n_tracks, device=device) if track_ids is None else track_ids.to(device)

    def uniform(*shape: int) -> torch.Tensor:
        return torch.rand(shape, generator=generator, device=device, dtype=dtype)

    track_id = pool[torch.randint(len(pool), (n,), generator=generator, device=device)]
    s = uniform(n) * env.tracks.length[track_id]
    max_lateral = torch.clamp(env.tracks.width[track_id] / 4, max=config.lateral)
    lateral = (2 * uniform(n) - 1) * max_lateral
    heading = (2 * uniform(n) - 1) * config.heading
    return track_id, s, lateral, heading


@dataclass(frozen=True)
class Rollout:
    """What happened to ``B`` cars over at most ``T`` steps.

    Per-car fields are ``(B,)``. ``steps`` counts the steps each car drove,
    which is also how many labels it produced. ``crash_step`` is the step on
    which a car left the track, or -1. ``progress`` is meters driven along the
    centerline before the car stopped. ``sq_error`` sums ``(learner -
    expert)^2`` over the car's steps, with the learner's output clipped to
    [-1, 1]; it is zero without a learner. ``final_index`` is the nearest
    centerline point where each car stopped, which for a crashed car is
    where it left the track.

    Recorded fields are ``None`` unless asked for. ``obs`` is ``(T, B,
    obs_dim)``; ``label``, ``action`` and ``active`` are ``(T, B)``, where
    ``active[t]`` marks the cars that drove on step ``t``. ``pos`` is ``(T +
    1, B, 2)``, frozen after a car stops.

    With a learner, ``step_sq_error`` and ``step_active`` are ``(T,)``: the
    sum of ``(learner - expert)^2`` over the cars that drove on step ``t``,
    and how many did. They are cheap to keep and show how disagreement
    with the expert evolves along the drive.
    """

    track_id: torch.Tensor
    crashed: torch.Tensor
    crash_step: torch.Tensor
    steps: torch.Tensor
    progress: torch.Tensor
    laps: torch.Tensor
    sq_error: torch.Tensor
    final_index: torch.Tensor
    obs: torch.Tensor | None = None
    label: torch.Tensor | None = None
    action: torch.Tensor | None = None
    active: torch.Tensor | None = None
    pos: torch.Tensor | None = None
    step_sq_error: torch.Tensor | None = None
    step_active: torch.Tensor | None = None

    @property
    def env_steps(self) -> int:
        return int(self.steps.sum().item())

    @property
    def learner_mse(self) -> float:
        """Mean squared error of the learner against the expert over all steps driven."""
        return (self.sq_error.sum() / self.steps.sum().clamp(min=1)).item()

    def labeled(self) -> Dataset:
        """Observations and expert labels of every step driven, with each car as an episode.

        Ordered car by car, and in time within each car. Episode ``i`` is car ``i``.
        """
        if self.obs is None:
            raise ValueError("rollout was run without record_labels")
        active = self.active.T
        episode = torch.arange(active.shape[0], device=active.device)[:, None].expand_as(active)
        return Dataset(self.obs.transpose(0, 1)[active], self.label.T[active], episode[active])


def rollout(
    env: RacingEnv,
    policy: Policy | None,
    track_id: torch.Tensor,
    s: torch.Tensor,
    lateral: torch.Tensor | float = 0.0,
    heading_offset: torch.Tensor | float = 0.0,
    *,
    max_steps: int,
    max_laps: float | None = None,
    beta: float | None = None,
    generator: torch.Generator | None = None,
    record_labels: bool = False,
    record_path: bool = False,
) -> Rollout:
    """Drive cars from the given poses until they crash, finish ``max_laps`` or run out of steps.

    With no ``policy`` the expert drives. With a policy, ``beta`` is the
    per-step probability of executing the expert's label instead of the
    learner's command; it defaults to 0. The learner's commands are scored
    against the expert's labels whichever one is executed.

    Random numbers are drawn from ``generator`` for the starting noise, the
    steering noise every step, and the expert-or-learner choice when ``0 <
    beta < 1``. A rollout without a policy therefore draws the same numbers
    as ``expert.run_laps``.
    """
    if policy is None:
        if beta not in (None, 1.0):
            raise ValueError("without a policy the expert drives, so beta must be 1")
        beta = 1.0
    elif beta is None:
        beta = 0.0
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be in [0, 1]")

    state = env.reset(track_id, s, lateral, heading_offset, generator)
    n = len(track_id)
    device = env.device
    crashed = state.where.off_track.clone()
    active = ~crashed
    crash_step = torch.where(crashed, 0, -1).to(device=device, dtype=torch.long)
    steps = torch.zeros(n, dtype=torch.long, device=device)
    sq_error = torch.zeros(n, dtype=env.dtype, device=device)
    obs_log, label_log, action_log, active_log = [], [], [], []
    step_sq_log, step_active_log = [], []
    path = [state.car.pos] if record_path else None

    for t in range(max_steps):
        if not active.any():
            break
        need_obs = policy is not None or record_labels
        obs = env.observe(state) if need_obs else None
        label = env.expert_action(state)
        if policy is None:
            action = label
        else:
            with torch.no_grad():
                learner = policy(obs).reshape(n).to(env.dtype).clamp(-1.0, 1.0)
            step_sq = torch.where(active, (learner - label).square(), 0.0)
            sq_error += step_sq
            step_sq_log.append(step_sq.sum())
            step_active_log.append(active.sum())
            if beta == 0.0:
                action = learner
            elif beta == 1.0:
                action = label
            else:
                use_expert = torch.rand(n, generator=generator, device=device, dtype=env.dtype) < beta
                action = torch.where(use_expert, label, learner)
        if record_labels:
            obs_log.append(obs)
            label_log.append(label)
            action_log.append(action)
            active_log.append(active.clone())

        state = _where(active, env.step(state, action, generator), state)
        steps += active
        newly_crashed = active & state.where.off_track
        crashed |= newly_crashed
        crash_step = torch.where(newly_crashed, t + 1, crash_step)
        active &= ~state.where.off_track
        if max_laps is not None:
            active &= env.laps(state) < max_laps
        if record_path:
            path.append(state.car.pos)

    def stack(log: list[torch.Tensor], *shape: int, dtype: torch.dtype = env.dtype) -> torch.Tensor | None:
        if not record_labels:
            return None
        if not log:  # every car started off the track
            return torch.zeros(0, n, *shape, dtype=dtype, device=device)
        return torch.stack(log)

    return Rollout(
        track_id=track_id,
        crashed=crashed,
        crash_step=crash_step,
        steps=steps,
        progress=state.where.progress,
        laps=env.laps(state),
        sq_error=sq_error,
        final_index=state.where.index,
        obs=stack(obs_log, env.obs_dim),
        label=stack(label_log),
        action=stack(action_log),
        active=stack(active_log, dtype=torch.bool),
        pos=torch.stack(path) if record_path else None,
        step_sq_error=torch.stack(step_sq_log) if step_sq_log else None,
        step_active=torch.stack(step_active_log) if step_active_log else None,
    )


def _where(mask: torch.Tensor, a, b):
    """Dataclass of tensors with ``a``'s fields where ``mask`` is true and ``b``'s elsewhere."""
    fields = {}
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if dataclasses.is_dataclass(x):
            fields[f.name] = _where(mask, x, y)
        else:
            m = mask.reshape(mask.shape + (1,) * (x.dim() - 1))
            fields[f.name] = torch.where(m, x, y)
    return type(a)(**fields)


@dataclass(frozen=True)
class Dataset:
    """Observations ``(N, obs_dim)``, the expert's labels ``(N,)``, and the episode of each label.

    ``episode`` is ``(N,)`` and identifies the rollout a label came from.
    Consecutive steps of one rollout are nearly identical, so anything that
    holds data out, such as a validation split, must hold out whole episodes.
    """

    obs: torch.Tensor
    label: torch.Tensor
    episode: torch.Tensor

    def __len__(self) -> int:
        return self.label.shape[0]

    @property
    def n_episodes(self) -> int:
        return int(self.episode.unique().numel())

    def select(self, index: torch.Tensor | slice) -> Dataset:
        return Dataset(self.obs[index], self.label[index], self.episode[index])

    def to(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> Dataset:
        return Dataset(self.obs.to(device, dtype), self.label.to(device, dtype), self.episode.to(device))

    @staticmethod
    def concat(parts: list[Dataset]) -> Dataset:
        """Join datasets, renumbering episodes so no two parts share one."""
        episodes, offset = [], 0
        for p in parts:
            episodes.append(p.episode + offset)
            if len(p):
                offset += int(p.episode.max().item()) + 1
        return Dataset(
            torch.cat([p.obs for p in parts]), torch.cat([p.label for p in parts]), torch.cat(episodes)
        )


@dataclass(frozen=True)
class Collection:
    """Labels gathered by ``collect`` and what they cost.

    ``env_steps`` counts every step driven, including any beyond ``n_labels``
    that were simulated and then dropped. ``learner_mse`` is NaN when the
    expert drove.
    """

    data: Dataset
    env_steps: int
    n_rollouts: int
    n_crashed: int
    learner_mse: float


def collect(
    env: RacingEnv,
    n_labels: int,
    horizon: int,
    policy: Policy | None = None,
    beta: float | None = None,
    starts: StartConfig = StartConfig(),
    batch_size: int = 1024,
    generator: torch.Generator | None = None,
    track_ids: torch.Tensor | None = None,
) -> Collection:
    """Exactly ``n_labels`` expert labels from rollouts of at most ``horizon`` steps.

    Each rollout starts at a pose drawn by ``sample_starts``, on one of
    ``track_ids`` if given, else on any track. Batches of
    rollouts run until enough labels exist, and the last rollout's labels
    are cut off at ``n_labels``. A learner that crashes produces fewer
    labels per rollout, so it takes more rollouts.
    """
    if n_labels < 1 or horizon < 1:
        raise ValueError("n_labels and horizon must be positive")
    parts: list[Dataset] = []
    have = env_steps = n_rollouts = n_crashed = 0
    sq_error = 0.0
    while have < n_labels:
        n = min(batch_size, math.ceil((n_labels - have) / horizon))
        track_id, s, lateral, heading = sample_starts(env, n, starts, generator, track_ids)
        result = rollout(
            env, policy, track_id, s, lateral, heading,
            max_steps=horizon, beta=beta, generator=generator, record_labels=True,
        )
        part = result.labeled()
        parts.append(part)
        have += len(part)
        env_steps += result.env_steps
        n_rollouts += n
        n_crashed += int(result.crashed.sum().item())
        sq_error += result.sq_error.sum().item()
    data = Dataset.concat(parts).select(slice(0, n_labels))
    mse = sq_error / env_steps if policy is not None else math.nan
    return Collection(data=data, env_steps=env_steps, n_rollouts=n_rollouts, n_crashed=n_crashed, learner_mse=mse)


def ray_balance_policy(env: RacingEnv, gain: float = 2.0) -> Policy:
    """A hand-written observation-only policy: steer toward the side with more room.

    Not a learner, just a stand-in that uses only what the learner sees, for
    demos and tests of the rollout loop.
    """
    n = env.sensor.config.n_rays
    half = n // 2

    def policy(obs: torch.Tensor) -> torch.Tensor:
        rays = obs[:, :n]
        return (gain * (rays[:, n - half :].mean(1) - rays[:, :half].mean(1))).clamp(-1.0, 1.0)

    return policy


def main(argv: list[str] | None = None) -> None:
    """Drive the expert and the ray-balance policy from the same starts and plot where they go."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from racing_dagger import plotstyle
    from racing_dagger.viz import draw_track

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--tracks", type=Path, default=Path("data/tracks/test.npz"))
    parser.add_argument("--n-cars", type=int, default=1000)
    parser.add_argument("--laps", type=float, default=2.0)
    parser.add_argument("--noise", type=float, default=0.3)
    parser.add_argument("--labels", type=int, default=100_000, help="size of the expert collection to time")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/rollout_demo.png"))
    args = parser.parse_args(argv)

    track_set = load_split(args.tracks)
    env = RacingEnv(TrackTensors.from_track_set(track_set), car=CarConfig(steer_noise=args.noise))
    gen = torch.Generator().manual_seed(args.seed)
    track_id, s, lateral, heading = sample_starts(env, args.n_cars, generator=gen)
    max_steps = env.steps_for_laps(args.laps, track_id)
    learner = ray_balance_policy(env)

    results = {}
    for name, policy in (("expert", None), ("ray balance", learner)):
        start = time.perf_counter()
        result = rollout(
            env, policy, track_id, s, lateral, heading,
            max_steps=max_steps, max_laps=args.laps, generator=torch.Generator().manual_seed(args.seed + 1),
        )
        seconds = time.perf_counter() - start
        results[name] = result
        mse = f"  mse vs expert {result.learner_mse:.4f}" if policy is not None else ""
        print(
            f"{name:12s} crash-free {1 - result.crashed.double().mean().item():6.1%}  "
            f"mean distance {result.progress.mean().item():6.0f} m  "
            f"{result.env_steps / seconds:9.0f} car-steps/s{mse}"
        )

    start = time.perf_counter()
    expert_data = collect(env, args.labels, horizon=500, generator=gen)
    seconds = time.perf_counter() - start
    print(
        f"collected {len(expert_data.data)} expert labels from {expert_data.n_rollouts} rollouts "
        f"in {seconds:.1f} s ({expert_data.n_crashed} crashed)"
    )

    # One track: both policies from the same four starts.
    k = int(track_id[0])
    n_show = 4
    show_id = torch.full((n_show,), k, dtype=torch.long)
    show_s = torch.linspace(0, 1, n_show + 1)[:-1] * env.tracks.length[k]
    plotstyle.setup()
    fig, axes = plt.subplots(1, 2, figsize=(plotstyle.WIDTH, 5.6), facecolor=plotstyle.SURFACE, layout="constrained")
    for ax, (name, policy) in zip(axes, (("expert", None), ("ray balance", learner))):
        result = rollout(
            env, policy, show_id, show_s,
            max_steps=env.steps_for_laps(1.0, show_id), max_laps=1.0,
            generator=torch.Generator().manual_seed(args.seed + 2), record_path=True,
        )
        draw_track(ax, track_set[k], color_curvature=False)
        # Keep the panel filling its slot (and its title clear of the figure title) by widening the view instead.
        ax.set_aspect("equal", adjustable="datalim")
        for i in range(n_show):
            path = result.pos[: int(result.steps[i]) + 1, i].numpy()
            ax.plot(path[:, 0], path[:, 1], lw=1.4, color=f"C{i}")
            ax.plot(*path[0], "o", color=f"C{i}", ms=4)
            if result.crashed[i]:
                ax.plot(*path[-1], "x", color="k", ms=8, mew=2)
        summary = results[name]
        ax.set_title(
            f"{name}\nover {args.n_cars} cars and {args.laps:g} laps: crash-free "
            f"{1 - summary.crashed.double().mean().item():.0%},\nmean distance {summary.progress.mean().item():.0f} m"
        )
    fig.suptitle(f"Steering noise {args.noise:g}: one lap from 4 starts on {track_set.split}[{k}] (crosses: crashes)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plotstyle.save(fig, args.out)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
