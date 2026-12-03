"""Why BC drives better at collection noise 0.002 while still barely correcting sideways offsets.

The static probe (scripts/probe_settings.py) finds that BC trained at noise
0 or 0.002 hardly steers back from a sideways offset, while noise 0.002 BC
drives much better. With the default rate limit the wheel reaches any
command within one step, so the wheel-angle input is the previous command.
A policy that copies it with gain near 1 keeps any steering error it makes;
a smaller gain lets errors die out. For each setting (LABEL=SWEEP_DIR),
using the BC and DAgger policies at one budget and width (seeds 0-4), this
measures:

* wheel gain: on straights, on the centerline and pointing along the track,
  the slope of the command against the wheel-angle input within +-0.2 (the
  expert ignores it: slope 0);
* recovery: from the same points, the car starts with the wheel turned to
  0.1 of full lock (otherwise centered and aligned) and the policy drives 80
  steps; mean |offset| / half-width over time among cars still on the
  track, its peak, and the share of cars that crash;
* own drives: 500 cars drive one lap from fixed random starts on the test
  tracks; the median and 95th percentile of |offset| / half-width over every
  step a car is on the track, and the crash-free rate.

Usage:
  uv run python scripts/probe_dynamics.py OUT_PREFIX LABEL=SWEEP_DIR [...] [--width 2] [--budget 10000]
writes OUT_PREFIX.png and OUT_PREFIX.csv.
"""

import argparse
import csv
import dataclasses
import os
from multiprocessing import get_context
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from racing_dagger.policy import MLPPolicy
from racing_dagger.rollout import ObsConfig, RacingEnv, _where, sample_starts

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out_prefix", type=Path)
parser.add_argument("settings", nargs="+", help="LABEL=SWEEP_DIR")
parser.add_argument("--width", type=float, default=2.0)
parser.add_argument("--budget", type=int, default=10000)
parser.add_argument("--seeds", type=int, default=5)
parser.add_argument("--cars", type=int, default=500)
parser.add_argument("--jobs", type=int, default=len(os.sched_getaffinity(0)))
args = parser.parse_args()
torch.set_grad_enabled(False)

split = Path("data/tracks" if args.width == 8 else f"data/tracks_w{args.width:g}") / "test.npz"
envs = {steer: RacingEnv.from_split(split, obs=ObsConfig(steer=steer)) for steer in (True, False)}
env0 = envs[True]
half = args.width / 2
max_steer = env0.car_config.max_steer

t = env0.tracks
rng = np.random.default_rng(0)
points = []
for k in range(t.n_tracks):
    n = int(t.n_points[k])
    curv = t.curvature[k, :n].abs().numpy()
    window = np.max([np.roll(curv, j) for j in range(-40, 41)], axis=0)
    straight = np.flatnonzero(window < 0.01)
    if len(straight):
        points += [(k, int(i)) for i in rng.choice(straight, size=min(3, len(straight)), replace=False)]
p_track = torch.tensor([p[0] for p in points])
p_s = torch.tensor([p[1] for p in points], dtype=torch.float32) * t.ds[p_track]
starts = sample_starts(env0, args.cars, generator=torch.Generator().manual_seed(7))
lap_steps = env0.steps_for_laps(1.0, starts[0])


def env_for(policy):
    return env0 if policy is None else envs[policy.obs_dim == env0.obs_dim]


def act(policy, env, state):
    return env.expert_action(state) if policy is None else policy(env.observe(state)).clamp(-1, 1)


def with_wheel(state, command):
    car = dataclasses.replace(state.car, steer=torch.full_like(state.car.steer, command * max_steer))
    return dataclasses.replace(state, car=car)


def wheel_gain(policy):
    env = env_for(policy)
    base = env.reset(p_track, p_s)
    xs = np.linspace(-0.2, 0.2, 9)
    ys = [act(policy, env, with_wheel(base, x)).mean().item() for x in xs]
    return float(np.polyfit(xs, ys, 1)[0])


def drive(policy, state, steps):
    """|offset| / half-width per step (NaN once off the track), and the crash mask."""
    env = env_for(policy)
    active = torch.ones(len(state.car.heading), dtype=torch.bool)
    out = []
    for _ in range(steps):
        lat = state.where.lateral.abs() / half
        out.append(torch.where(active, lat, torch.nan))
        state = _where(active, env.step(state, act(policy, env, state)), state)
        active &= ~state.where.off_track
    return torch.stack(out).numpy(), ~active.numpy()


def recovery(policy):
    """Mean |offset| / half-width per step over the cars still on the track, and the share that crashed."""
    env = env_for(policy)
    lat, crashed = drive(policy, with_wheel(env.reset(p_track, p_s), 0.1), 80)
    on = ~np.isnan(lat)
    mean = np.where(on.any(1), np.nansum(lat, axis=1) / np.maximum(on.sum(1), 1), np.nan)
    return mean, float(crashed.mean())


def own_drive(policy):
    env = env_for(policy)
    lat, crashed = drive(policy, env.reset(*starts), lap_steps)
    on = lat[~np.isnan(lat)]
    return float(np.median(on)), float(np.quantile(on, 0.95)), float(1 - crashed.mean())


rows, rec_curves = [], {}
groups = [("expert", None, [None])]
for item in args.settings:
    label, root = item.split("=", 1)
    for method in ("bc", "dagger"):
        paths = [Path(root) / f"{method}_w{args.width:g}_N{args.budget}_seed{i}/policy.pt" for i in range(args.seeds)]
        paths = [p for p in paths if p.exists()]
        if paths:
            groups.append((label, method, [MLPPolicy.load(p) for p in paths]))


def measure(task):
    torch.set_num_threads(1)
    g, i = task
    policy = groups[g][2][i]
    return task, wheel_gain(policy), recovery(policy), own_drive(policy)


tasks = [(g, i) for g, (_, _, policies) in enumerate(groups) for i in range(len(policies))]
with get_context("fork").Pool(args.jobs) as pool:
    results = {task: rest for task, *rest in pool.imap_unordered(measure, tasks)}
for g, (label, method, policies) in enumerate(groups):
    mine = [results[(g, i)] for i in range(len(policies))]
    gains = [m[0] for m in mine]
    recs = np.array([m[1][0] for m in mine])
    rec_crash = [m[1][1] for m in mine]
    own = np.array([m[2] for m in mine])
    rec_curves[(label, method)] = np.nanmean(recs, axis=0)
    rows.append({"setting": label, "method": method or "expert", "width": args.width, "budget": args.budget,
                 "seeds": len(policies) if method else 0,
                 "wheel_gain": float(np.mean(gains)), "wheel_gain_min": float(np.min(gains)),
                 "wheel_gain_max": float(np.max(gains)),
                 "recovery_peak": float(np.nanmean(np.nanmax(recs, axis=1))),
                 "recovery_at_80": float(np.nanmean(recs[:, -1])), "recovery_crashed": float(np.mean(rec_crash)),
                 "own_offset_median": float(own[:, 0].mean()), "own_offset_p95": float(own[:, 1].mean()),
                 "crash_free": float(own[:, 2].mean())})
    r = rows[-1]
    print(f"{label:24s} {r['method']:6s} gain {r['wheel_gain']:5.2f} [{r['wheel_gain_min']:.2f},{r['wheel_gain_max']:.2f}]  "
          f"recovery peak {r['recovery_peak']:.3f} end {r['recovery_at_80']:.3f} crashed {r['recovery_crashed']:.2f}  own |offset| median "
          f"{r['own_offset_median']:.3f} p95 {r['own_offset_p95']:.3f}  crash-free {r['crash_free']:.3f}", flush=True)

args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
with open(args.out_prefix.with_suffix(".csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

SURFACE, MUTED, GRID = "#fcfcfb", "#52514e", "#e4e3df"
PALETTE = ["#0b0b0b", "#8c8c8c", "#2a78d6", "#2e9e5b", "#eb6834", "#8d5bd6", "#c9a227", "#d6457a"]
labels = [g[0] for g in groups if g[0] != "expert"]
labels = list(dict.fromkeys(labels))
color = {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(labels)}
color["expert"] = MUTED
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1.2, 1]})
for ax in axes:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)

bc_rows = [r for r in rows if r["method"] in ("bc", "expert")]
y = np.arange(len(bc_rows))[::-1]
ax = axes[0]
for yi, r in zip(y, bc_rows):
    c = color[r["setting"]]
    ax.plot([r["wheel_gain_min"], r["wheel_gain_max"]], [yi, yi], color=c, lw=1)
    ax.plot(r["wheel_gain"], yi, "o", color=c, ms=6)
ax.axvline(1, color=MUTED, lw=0.8, ls=(0, (2, 2)))
ax.set_yticks(y, [r["setting"] if r["method"] == "expert" else f"BC, {r['setting']}" for r in bc_rows], fontsize=7.5)
ax.set_xlabel("command per unit of wheel-angle input (1 = copies it)")
ax.set_title("How much BC copies the wheel angle", fontsize=10)

ax = axes[1]
steps = np.arange(80)
for (label, method), curve in rec_curves.items():
    if method in ("bc", None):
        ax.plot(steps, curve, color=color[label], lw=2 if method else 1.5,
                ls="-" if method else (0, (4, 3)), label=label if method is None else f"BC, {label}")
ax.set_yscale("log")
ax.set_xlabel("steps after the wheel is turned to 0.1 of full lock")
ax.set_ylabel("mean |offset| / half-width")
ax.set_title("Recovery from a steering error on a straight", fontsize=10)
ax.legend(fontsize=7.5, frameon=False)

ax = axes[2]
for r in bc_rows:
    ax.plot(r["own_offset_p95"], 100 * r["crash_free"], "o", color=color[r["setting"]], ms=7, alpha=0.85,
            label=r["setting"] if r["method"] == "expert" else f"BC, {r['setting']}")
ax.legend(fontsize=7, frameon=False, loc="lower left")
ax.set_xscale("log")
ax.set_xlabel("95th percentile |offset| / half-width on its own drives")
ax.set_ylabel("crash-free (%)")
ax.set_title("How far BC strays on its own laps", fontsize=10)
fig.suptitle(f"BC's closed-loop behavior on {args.width:g} m tracks, {args.budget // 1000}k labels, "
             f"mean over seeds 0-{args.seeds - 1}", fontsize=10)
fig.tight_layout()
fig.savefig(args.out_prefix.with_suffix(".png"), dpi=140, facecolor=SURFACE)
print(f"wrote {args.out_prefix.with_suffix('.png')} and {args.out_prefix.with_suffix('.csv')}")
