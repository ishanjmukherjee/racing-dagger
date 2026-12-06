"""Where the expert's demonstration data sits on the track.

Generates expert collection rollouts exactly as the sweeps collect them:
200-step rollouts (``--horizon``) that start centered and aligned at random
points on the collection tracks (all training tracks except the last 100,
which are held out for choosing checkpoints), with the expert driving under
the given steering noise. Every state of every rollout up to a crash is one
labeled state of the dataset.

Writes two figures, rows for track widths and columns for noise levels:

* OUT with ``_unrolled`` added: each of the first rollouts drawn as sideways
  offset against distance driven along the centerline, as if the track were
  straightened out, with the track edges marked. A crash ends a line at an
  edge.
* OUT with ``_histogram`` added: the distribution of sideways offset over all
  labeled states, with the edges marked and the share of states more than
  10 cm from the centerline printed in each panel.

With ``--shared-axes`` every panel gets the same axes, spanning the widest
track, and the histograms use one 2.5 cm bin width so counts compare across
panels; ``_shared`` is added to both file names.

Usage: uv run python scripts/plot_expert_data.py OUT.png [--noise 0 0.2 0.5] [--widths 8 3 2.5 2] [--shared-axes]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from racing_dagger import plotstyle
from racing_dagger.car import CarConfig
from racing_dagger.plotstyle import GRID, MUTED, SURFACE
from racing_dagger.rollout import RacingEnv, _where, sample_starts

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("out", type=Path)
parser.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.2, 0.5])
parser.add_argument("--widths", type=float, nargs="+", default=[8, 3, 2.5, 2])
parser.add_argument("--horizon", type=int, default=200)
parser.add_argument("--rollouts", type=int, default=500, help="rollouts for the histogram (500 x 200 = 100k labels)")
parser.add_argument("--drawn", type=int, default=40, help="rollouts drawn in the unrolled view")
parser.add_argument("--select-tracks", type=int, default=100)
parser.add_argument(
    "--shared-axes", action="store_true",
    help="give every panel the same axes (and the histograms one bin width); adds _shared to the file names",
)
args = parser.parse_args()


def expert_rollouts(width, noise):
    """Sideways offset and distance driven at every labeled state; NaN after a crash or the end."""
    tracks = Path("data/tracks" if width == 8 else f"data/tracks_w{width:g}") / "train.npz"
    env = RacingEnv.from_split(tracks, car=CarConfig(steer_noise=noise))
    usable = torch.arange(env.tracks.n_tracks - args.select_tracks)
    g = torch.Generator().manual_seed(0)
    state = env.reset(*sample_starts(env, args.rollouts, generator=g, track_ids=usable), generator=g)
    active = torch.ones(args.rollouts, dtype=torch.bool)
    lateral = np.full((args.horizon, args.rollouts), np.nan)
    progress = np.full((args.horizon + 1, args.rollouts), np.nan)
    progress[0] = 0.0
    for t in range(args.horizon):
        lateral[t, active.numpy()] = state.where.lateral[active].numpy()
        state = _where(active, env.step(state, env.expert_action(state), g), state)
        progress[t + 1, active.numpy()] = state.where.progress[active].numpy()
        crashed_now = active & state.where.off_track
        # Draw a crashing rollout to the edge it left by.
        lateral_next = state.where.lateral.clamp(-width / 2, width / 2)
        if t + 1 < args.horizon:
            lateral[t + 1, crashed_now.numpy()] = lateral_next[crashed_now].numpy()
        active &= ~state.where.off_track
    crashed = (~active).numpy()
    return lateral, progress[:-1], crashed


EDGE = "#0b0b0b"
LINE = "#2a78d6"
plotstyle.setup()
# One row per track width and one column per noise level, so a row is at most three panels wide.
nr, nc = len(args.widths), len(args.noise)
results = {(n, w): expert_rollouts(w, n) for n in args.noise for w in args.widths}
# With --shared-axes every panel spans the widest track and histograms share one 2.5 cm bin width.
WIDEST = max(args.widths)
SHARED_BINS = np.arange(-WIDEST / 2, WIDEST / 2 + 1e-9, 0.025)
SUFFIX = "_shared" if args.shared_axes else ""


def panels():
    fig, axes = plt.subplots(nr, nc, figsize=(plotstyle.WIDTH, 1.4 + 2.1 * nr), squeeze=False, facecolor=SURFACE,
                             sharex=args.shared_axes, sharey=args.shared_axes, layout="constrained")
    fig.get_layout_engine().set(wspace=0.06)  # room between one panel's last x tick label and the next's first
    for ax in axes.flat:
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axes


# Unrolled view.
fig, axes = panels()
for c, noise in enumerate(args.noise):
    for r, w in enumerate(args.widths):
        ax = axes[r, c]
        lateral, progress, crashed = results[(noise, w)]
        for i in range(min(args.drawn, lateral.shape[1])):
            ax.plot(progress[:, i], lateral[:, i], color=LINE, lw=0.9, alpha=0.6)
            if crashed[i]:
                last = np.flatnonzero(~np.isnan(lateral[:, i]))[-1]
                ax.plot(progress[last, i], lateral[last, i], "x", color=EDGE, ms=6, mew=1.6)
        for edge in (-w / 2, w / 2):
            ax.axhline(edge, color=EDGE, lw=1.8)
        ax.axhline(0, color=MUTED, lw=1.1, ls=(0, (4, 3)))
        ax.set_ylim(-WIDEST / 2 * 1.08, WIDEST / 2 * 1.08) if args.shared_axes else ax.set_ylim(-w / 2 * 1.08, w / 2 * 1.08)
        ax.set_xlim(0, args.horizon * 0.5)
        # Panels in a row share the width's y range, and every panel the distance range: label the outer ones.
        ax.tick_params(labelleft=c == 0, labelbottom=r == nr - 1)
        if r == 0:
            ax.set_title(f"noise {noise:g}")
        if c == 0:
            ax.set_ylabel(f"track width {w:g} m\nsideways offset (m)")
fig.supxlabel("distance driven from the start (m)", fontsize=plotstyle.FONT, color=MUTED)
fig.suptitle(plotstyle.wrap(f"Expert demonstration rollouts, track straightened out: first {args.drawn} rollouts "
                            "per panel (black lines: track edges; crosses: crashes)"))
unrolled = args.out.with_name(args.out.stem + "_unrolled" + SUFFIX + args.out.suffix)
plotstyle.save(fig, unrolled)
plt.close(fig)

# Histogram of sideways offset over all labeled states.
fig, axes = panels()
print(f"{'noise':>5} {'width':>5} | labels | median |offset| | 95th pct | 99th pct | > 10 cm | rollouts crashed")
for c, noise in enumerate(args.noise):
    for r, w in enumerate(args.widths):
        ax = axes[r, c]
        lateral, _, crashed = results[(noise, w)]
        vals = lateral[~np.isnan(lateral)]
        bins = SHARED_BINS if args.shared_axes else np.linspace(-w / 2, w / 2, 81)
        ax.hist(vals, bins=bins, color=LINE, alpha=0.85)
        for edge in (-w / 2, w / 2):
            ax.axvline(edge, color=EDGE, lw=1.8)
        far = np.mean(np.abs(vals) > 0.1)
        a = np.abs(vals)
        ax.text(0.06, 0.95, f"{far:.1%}", transform=ax.transAxes, va="top", color=MUTED)
        ax.set_xlim(-WIDEST / 2 * 1.05, WIDEST / 2 * 1.05) if args.shared_axes else ax.set_xlim(-w / 2 * 1.05, w / 2 * 1.05)
        if not args.shared_axes:
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        if r == 0:
            ax.set_title(f"noise {noise:g}")
        if c == 0:
            ax.set_ylabel(f"track width {w:g} m\nlabeled states")
        print(f"{noise:>5g} {w:>5g} | {len(vals):6d} | {np.median(a):14.3f} m | {np.quantile(a, 0.95):6.2f} m | "
              f"{np.quantile(a, 0.99):6.2f} m | {far:7.1%} | {crashed.mean():.1%}")
fig.supxlabel("sideways offset (m), edges in black", fontsize=plotstyle.FONT, color=MUTED)
fig.suptitle(plotstyle.wrap(f"Sideways offset of every labeled state in {args.rollouts} expert rollouts "
                            f"({args.rollouts * args.horizon // 1000}k labels if none crash), as the sweeps collect "
                            "them. Number in each panel: share of states more than 10 cm off the centerline."))
hist = args.out.with_name(args.out.stem + "_histogram" + SUFFIX + args.out.suffix)
plotstyle.save(fig, hist)
print(f"wrote {unrolled} and {hist}")
