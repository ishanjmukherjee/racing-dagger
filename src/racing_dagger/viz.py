"""Static figures of tracks and, later, trajectories."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from racing_dagger import plotstyle
from racing_dagger.tracks import Track, load_split


def draw_track(ax: plt.Axes, track: Track, color_curvature: bool = True) -> None:
    """Draw the edges, the centerline colored by curvature, and the start direction."""
    for edge in (track.left, track.right):
        closed = np.vstack([edge, edge[:1]])
        ax.plot(closed[:, 0], closed[:, 1], color="0.2", lw=0.8)
    c = np.vstack([track.centerline, track.centerline[:1]])
    if color_curvature:
        segments = np.stack([c[:-1], c[1:]], axis=1)
        limit = 0.1
        lines = LineCollection(segments, cmap="coolwarm", norm=plt.Normalize(-limit, limit), lw=1.2)
        lines.set_array(track.curvature)
        ax.add_collection(lines)
    else:
        ax.plot(c[:, 0], c[:, 1], color="0.6", lw=0.6, ls="--")
    p, t = track.centerline[0], track.tangent[0]
    ax.annotate("", xy=p + 12 * t, xytext=p, arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 1.5})
    ax.plot(*p, "ko", ms=3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_track_grid(tracks: list[Track], titles: list[str], path: Path, ncols: int = 4) -> None:
    plotstyle.setup()
    nrows = int(np.ceil(len(tracks) / ncols))
    side = plotstyle.WIDTH / ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(plotstyle.WIDTH, (side + 0.45) * nrows), squeeze=False,
                             facecolor=plotstyle.SURFACE, layout="constrained")
    fig.get_layout_engine().set(wspace=0.05, hspace=0.03)
    for ax in axes.flat[len(tracks):]:
        ax.axis("off")
    for ax, track, title in zip(axes.flat, tracks, titles):
        draw_track(ax, track)
        ax.set_title(title, fontsize=plotstyle.SMALL)
    path.parent.mkdir(parents=True, exist_ok=True)
    plotstyle.save(fig, path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot a grid of tracks from a split file.")
    parser.add_argument("split_file", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=16)
    args = parser.parse_args(argv)

    track_set = load_split(args.split_file)
    tracks = track_set.tracks[: args.n]
    titles = [
        f"{track_set.split}[{i}]  {t.length:.0f} m\n"
        f"{'CW' if t.clockwise else 'CCW'}  r_min {1 / np.abs(t.curvature).max():.0f} m"
        for i, t in enumerate(tracks)
    ]
    plot_track_grid(tracks, titles, args.out)


if __name__ == "__main__":
    main()
