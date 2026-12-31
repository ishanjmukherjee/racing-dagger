"""Draw training tracks as the blog post's link preview image and thumbnail.

Usage: uv run python scripts/plot_track_previews.py [out_dir]

Writes track_preview.png (1200 x 630 px, eight tracks) and track_thumbnail.png
(288 x 216 px, one track, shown at a third of that size). Unlike the track grid
of `racing_dagger.viz`, they have no text, the road is filled with the color of
its curvature, and all tracks have the same scale, so that the road is as wide on
one as on another. All of them are driven counterclockwise, so that bends into
the track's inside are blue and bends around it are red. A dot marks the start,
and a triangle on it the direction.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image

from racing_dagger.tracks import Track, load_split

BACKGROUND = "#fdfdfd"  # the website's
# Stronger than coolwarm at both ends, since the pictures are shown small. Blue is a right turn, red a left turn.
CURVATURE = LinearSegmentedColormap.from_list(
    "curvature", ["#1034e0", "#4d86ff", "#c9d8f5", "#ececec", "#f8cdbb", "#ff6a3d", "#d8101c"])
LIMIT = 0.08  # 1/m, the curvature of the strongest color
OVERSAMPLE = 4  # drawn this much larger, then scaled down, so that the colors have no seams


@dataclass
class Style:
    """Sizes in pixels."""

    meter: float
    edge: float
    head: float  # length and width of the arrow's head
    dot: float  # diameter of the dot at the start line, which touches the flat end of the head


def draw_track(ax: plt.Axes, track: Track, center: tuple[float, float], style: Style) -> None:
    """Draw a track, with a dot at the start line and an arrowhead on it in the driving direction."""
    points = np.vstack([track.left, track.right])
    low, high = points.min(axis=0), points.max(axis=0)

    def place(xy: np.ndarray) -> np.ndarray:
        return (np.vstack([xy, xy[:1]]) - (low + high) / 2) * style.meter + np.array(center)

    left, right, middle = place(track.left), place(track.right), place(track.centerline)
    pt = 72 / ax.figure.dpi  # points per pixel, as line widths are in points
    road = np.stack([left[:-1], left[1:], right[1:], right[:-1]], axis=1)
    ax.add_collection(PolyCollection(road, array=track.curvature, cmap=CURVATURE, norm=Normalize(-LIMIT, LIMIT),
                                     antialiased=False, linewidth=0.3 * pt, edgecolor="face", zorder=1))
    for edge in (left, right):
        ax.fill(*edge.T, facecolor="none", edgecolor="k", lw=style.edge * pt, joinstyle="round", zorder=2)

    # The head points along the road where the head is, so that it stays between the edges.
    distance = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))])

    def along(d: float) -> np.ndarray:
        return np.array([np.interp(d, distance, middle[:, 0]), np.interp(d, distance, middle[:, 1])])

    corner = 0.08 * style.head  # radius of the rounded corners
    base, tip = along(0.45 * style.dot + corner), along(0.45 * style.dot + style.head - 2 * corner)
    across = np.array([base[1] - tip[1], tip[0] - base[0]]) / np.linalg.norm(tip - base)
    half = style.head / 2 - corner
    ax.fill(*np.stack([tip, base + across * half, base - across * half]).T, facecolor="k", edgecolor="k",
            lw=2 * corner * pt, joinstyle="round", zorder=3)
    ax.plot(*middle[0], "o", color="k", ms=style.dot * pt, mew=0, zorder=3)


def picture(size: tuple[int, int], tracks: list[tuple[Track, tuple[float, float]]], style: Style,
            path: Path) -> None:
    """Draw tracks at their centers, in pixels from the bottom left, and save a picture of `size` pixels."""
    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor=BACKGROUND)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, size[0]), ylim=(0, size[1]))
    ax.axis("off")
    for track, center in tracks:
        draw_track(ax, track, center, style)
    fig.canvas.draw()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100 * OVERSAMPLE)
    plt.close(fig)
    Image.open(path).convert("RGB").resize(size, Image.Resampling.LANCZOS).save(path, optimize=True)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/track_previews")
    tracks = load_split("data/tracks/train.npz").tracks
    # Two rows of four: counterclockwise, 479-520 m long and up to 165 m across, with a variety of shapes. Their
    # start lines, and that of the thumbnail's track, are on fairly straight road, where the arrow stands out.
    grid = [(tracks[i], (165 + 290 * (n % 4), 459 - 288 * (n // 4)))
            for n, i in enumerate([728, 989, 244, 7, 405, 915, 542, 684])]
    picture((1200, 630), grid, Style(meter=1.62, edge=2.2, head=12, dot=7), out / "track_preview.png")
    picture((288, 216), [(tracks[459], (144, 108))], Style(meter=1.52, edge=2.6, head=13, dot=7.5),
            out / "track_thumbnail.png")
