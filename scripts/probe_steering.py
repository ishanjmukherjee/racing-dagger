"""How do trained policies steer when the car is off-center on a straight?

On 2 m test tracks, pick points on straight stretches (no turn tighter than
100 m within 20 m either side). Place the car there with the wheels straight,
at a range of sideways offsets (heading along the track) and a range of
heading errors (on the centerline), and compare each policy's command with the
expert's label at the same state. Positive offsets and commands are to the
driver's left, so a policy that steers back toward the center has a negative
slope against offset.

Usage, from the repository root:
  uv run python scripts/probe_steering.py SWEEP_DIR OUT.png
where SWEEP_DIR holds bc_w2_N3000_seed*, bc_w2_N100000_seed* and
dagger_w2_N100000_seed* runs with their policy.pt files.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from racing_dagger import plotstyle
from racing_dagger.plotstyle import GRID, MUTED, SURFACE
from racing_dagger.policy import MLPPolicy
from racing_dagger.rollout import RacingEnv
from racing_dagger.runs import require_runs

SWEEP, out = Path(sys.argv[1]), Path(sys.argv[2])
require_runs(SWEEP)

env = RacingEnv.from_split("data/tracks_w2/test.npz")
t = env.tracks
rng = np.random.default_rng(0)
points = []
for k in range(t.n_tracks):
    n = int(t.n_points[k])
    curv = t.curvature[k, :n].abs().numpy()
    window = np.max([np.roll(curv, j) for j in range(-40, 41)], axis=0)
    straight = np.flatnonzero(window < 0.01)
    if len(straight):
        points += [(k, int(i)) for i in rng.choice(straight, size=min(3, len(straight)), replace=False)]
track_id = torch.tensor([p[0] for p in points])
s = torch.tensor([p[1] for p in points], dtype=torch.float32) * t.ds[track_id]
print(f"{len(points)} straight points on {len(set(track_id.tolist()))} tracks")


def probe(policy, lateral, heading):
    """Mean command over the straight points at one offset and heading error."""
    state = env.reset(track_id, s, torch.full_like(s, lateral), torch.full_like(s, heading))
    obs = env.observe(state)
    with torch.no_grad():
        learner = policy(obs).clamp(-1, 1) if policy is not None else env.expert_action(state)
    return learner.mean().item()


offsets = np.linspace(-0.9, 0.9, 19)
headings = np.linspace(-0.25, 0.25, 21)
groups = {
    "expert": [None],
    "BC, 3k labels": [MLPPolicy.load(SWEEP / f"bc_w2_N3000_seed{i}/policy.pt") for i in range(5)],
    "BC, 100k labels": [MLPPolicy.load(SWEEP / f"bc_w2_N100000_seed{i}/policy.pt") for i in range(5)],
    "DAgger, 100k labels": [MLPPolicy.load(SWEEP / f"dagger_w2_N100000_seed{i}/policy.pt") for i in range(5)],
}
style = {
    "expert": dict(color=MUTED, ls=(0, (4, 3)), lw=2.6),
    "BC, 3k labels": dict(color="#86b6ef", lw=2.6),
    "BC, 100k labels": dict(color="#104281", lw=2.6),
    "DAgger, 100k labels": dict(color="#eb6834", lw=2.6),
}

plotstyle.setup()
fig, axes = plt.subplots(1, 2, figsize=(plotstyle.WIDTH, 5.6), facecolor=SURFACE, layout="constrained")
for ax, xs, kind, xlabel in (
    (axes[0], offsets, "lateral", "sideways offset from centerline (m),\n+ is left; track edge at +-1 m"),
    (axes[1], headings, "heading", "heading error (rad),\n+ is pointing left of the track"),
):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="#b0afa8", lw=1.1)
    ax.axvline(0, color="#b0afa8", lw=1.1)
    for name, policies in groups.items():
        curves = np.array([[probe(p, x, 0.0) if kind == "lateral" else probe(p, 0.0, x) for x in xs] for p in policies])
        for c in curves:
            if len(policies) > 1:
                ax.plot(xs, c, color=style[name]["color"], lw=1.1, alpha=0.35)
        ax.plot(xs, curves.mean(0), label=name, **style[name])
        if kind == "lateral":
            near = np.abs(xs) <= 0.3
            slopes = [np.polyfit(xs[near], c[near], 1)[0] for c in curves]
            far = [c[np.argmin(np.abs(xs - 0.8))] for c in curves]
            print(f"{name:20s} slope near center {np.mean(slopes):+.3f} per m (seeds {' '.join(f'{v:+.2f}' for v in slopes)}); "
                  f"command at +0.8 m: {' '.join(f'{v:+.2f}' for v in far)}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("steering command (+ is left)")
axes[0].set_title("Car placed off-center on a straight,\npointing along the track")
axes[1].set_title("Car on the centerline of a straight,\npointing off-angle")
fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
fig.suptitle("How policies steer on 2 m straights. Thick: mean over 5 seeds; thin: each seed.")
plotstyle.save(fig, out)
print(f"wrote {out}")
