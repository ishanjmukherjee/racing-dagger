"""Driving a policy on held-out tracks and summarizing how it went.

``evaluate`` starts ``n_cars`` cars at random points on random tracks and
drives each for ``laps`` laps or until it crashes. It returns a summary and
per-car arrays.

The summary reports

* the crash-free rate with its binomial standard error over cars,
* distance driven before crashing or finishing: mean, median, 10th and 90th
  percentiles,
* the learner's imitation error on the states it visited, against the
  expert's labels of those states,
* where crashes happen: for each crashed car, the tightest turn radius
  within ``crash_window`` meters of centerline before the point where it
  left the track, summarized by its median and the fractions of crashes
  near turns tighter than 6 m and 8 m and on gentle sections wider than
  15 m.

The per-car arrays keep every car's track, start, distance, outcome and crash
turn radius, so crashes can be broken down later without re-running. Each
car's ``lap_steps`` is how many steps a lap of its track takes at the car's
speed. For a learner, ``step_sq_error_sum`` and ``step_active`` add, at each
step of the drive, the squared disagreement with the expert over the cars
still driving and how many there are.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from racing_dagger.rollout import Policy, RacingEnv, rollout, sample_starts


def crash_turn_radius(env: RacingEnv, track_id: torch.Tensor, index: torch.Tensor, window: float) -> torch.Tensor:
    """Tightest turn radius over ``window`` meters of centerline ending at ``index``, per car."""
    t = env.tracks
    back = math.ceil(window / t.ds.min().item())
    offsets = torch.arange(-back, 1, device=index.device)
    n = t.n_points[track_id][:, None]
    idx = torch.remainder(index[:, None] + offsets[None, :], n)
    within = (-offsets[None, :] * t.ds[track_id][:, None]) <= window
    curvature = t.curvature[track_id[:, None], idx].abs().masked_fill(~within, 0.0)
    return 1.0 / curvature.amax(dim=1)


def evaluate(
    env: RacingEnv,
    policy: Policy | None,
    n_cars: int = 500,
    laps: float = 1.0,
    generator: torch.Generator | None = None,
    crash_window: float = 10.0,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Drive ``policy`` (the expert if ``None``) and return a summary and per-car arrays."""
    track_id, s, lateral, heading = sample_starts(env, n_cars, generator=generator)
    result = rollout(
        env, policy, track_id, s, lateral, heading,
        max_steps=env.steps_for_laps(laps, track_id), max_laps=laps, generator=generator,
    )
    crashed = result.crashed
    radius = torch.full((n_cars,), math.nan, dtype=env.dtype, device=env.device)
    if crashed.any():
        radius[crashed] = crash_turn_radius(env, track_id[crashed], result.final_index[crashed], crash_window)

    distance = result.progress.double().cpu().numpy()
    p = 1.0 - crashed.double().mean().item()
    crash_r = radius[crashed].double().cpu().numpy()
    summary = {
        "n_cars": n_cars,
        "laps": laps,
        "crash_free": p,
        "crash_free_se": math.sqrt(p * (1 - p) / n_cars),
        "distance_mean": float(distance.mean()),
        "distance_median": float(np.median(distance)),
        "distance_p10": float(np.quantile(distance, 0.1)),
        "distance_p90": float(np.quantile(distance, 0.9)),
        "learner_state_mse": result.learner_mse if policy is not None else math.nan,
        "crash_turn_radius": None
        if len(crash_r) == 0
        else {
            "window_m": crash_window,
            "median": float(np.median(crash_r)),
            "frac_below_6m": float(np.mean(crash_r < 6)),
            "frac_below_8m": float(np.mean(crash_r < 8)),
            "frac_above_15m": float(np.mean(crash_r > 15)),
        },
    }
    per_car = {
        "track_id": track_id.cpu().numpy(),
        "start_s": s.double().cpu().numpy(),
        "distance": distance,
        "crashed": crashed.cpu().numpy(),
        "crash_step": result.crash_step.cpu().numpy(),
        "crash_turn_radius": radius.double().cpu().numpy(),
        "learner_sq_error": result.sq_error.double().cpu().numpy(),
        "steps": result.steps.cpu().numpy(),
        "lap_steps": torch.ceil(env.tracks.length[track_id] / env.car_config.step_length).long().cpu().numpy(),
    }
    if result.step_sq_error is not None:
        per_car["step_sq_error_sum"] = result.step_sq_error.double().cpu().numpy()
        per_car["step_active"] = result.step_active.cpu().numpy()
    return summary, per_car


class DrivingSelector:
    """Scores a policy by how far it drives, for choosing among training checkpoints.

    ``n_cars`` cars start from fixed random points on ``track_ids`` (held-out
    training tracks, never used to collect data) and drive for at most
    ``steps`` steps. The score is the mean distance driven along the
    centerline before crashing or running out of steps, in meters. The same
    starts and random numbers are used for every call, so checkpoints are
    compared on identical drives. Scoring costs simulator steps but no expert
    labels.
    """

    def __init__(
        self,
        env: RacingEnv,
        track_ids: torch.Tensor,
        n_cars: int = 64,
        steps: int = 400,
        seed: int = 0,
    ):
        self.env = env
        self.steps = steps
        self.seed = seed
        self.starts = sample_starts(env, n_cars, generator=torch.Generator().manual_seed(seed), track_ids=track_ids)

    @property
    def max_score(self) -> float:
        return self.steps * self.env.car_config.step_length

    def __call__(self, policy: Policy) -> float:
        track_id, s, lateral, heading = self.starts
        result = rollout(
            self.env, policy, track_id, s, lateral, heading,
            max_steps=self.steps, generator=torch.Generator().manual_seed(self.seed + 1),
        )
        return result.progress.mean().item()
