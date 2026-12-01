"""What each steering-noise level does to the expert's collection rollouts.

The expert drives 2000 rollouts of 200 steps from random starts at each
noise level on 8, 3, 2.5 and 2 m wide tracks. For each, prints the share of
rollouts that crash and how far its labeled states sit from the centerline
as a fraction of the half-width: median, 95th percentile, and the share
beyond half of it.

Usage, from the repository root: uv run python scripts/noise_drift.py
"""
import torch
from racing_dagger.car import CarConfig
from racing_dagger.rollout import RacingEnv, sample_starts, _where

n_cars, steps = 2000, 200
print(f"{'width':>5} {'noise':>5} | {'crashed':>7} | median |lat|/half  p95 |lat|/half  share of labels beyond half the half-width")
for w, d in ((8, "data/tracks"), (3, "data/tracks_w3"), (2.5, "data/tracks_w2.5"), (2, "data/tracks_w2")):
    for noise in (0.0, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7):
        env = RacingEnv.from_split(f"{d}/train.npz", car=CarConfig(steer_noise=noise))
        g = torch.Generator().manual_seed(0)
        tid, s, lat, h = sample_starts(env, n_cars, generator=g)
        st = env.reset(tid, s, lat, h, g)
        active = torch.ones(n_cars, dtype=torch.bool)
        lats = []
        for _ in range(steps):
            lats.append(st.where.lateral.abs()[active])
            st = _where(active, env.step(st, env.expert_action(st), g), st)
            active &= ~st.where.off_track
        half = w / 2
        L = torch.cat(lats) / half
        print(f"{w:>5g} {noise:>5.2f} | {100 * (~active).float().mean():6.1f}% | {L.median():18.2f} {L.quantile(0.95):18.2f} {100 * (L > 0.5).float().mean():30.1f}%")
