"""Draw training tracks as the blog post's link preview image, thumbnail and banner.

Usage: uv run python scripts/plot_track_previews.py [out_dir]

Writes track_preview.png (1200 x 630 px, eight tracks), track_thumbnail.png
(288 x 216 px, one track, shown at a third of that size) and track_banner.png
(1600 x 200 px, the eight tracks in a row, shown at about 0.4 times that size above
the title). Unlike the track grid of `racing_dagger.viz`, they have no text, the road is filled with the color of
its curvature, and the road is not to scale: it is equally wide on every track, and
wide enough for the arrow. All of them are driven counterclockwise, so that bends into
the track's inside are blue and bends around it are red. An arrow from a dot
at the start line shows the direction.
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

    road: float  # width, between the middles of its edges
    edge: float
    arrow: float  # length of the arrow, from the center of the dot at the start line to the tip
    head: float  # length and width of the arrow's head
    stem: float
    dot: float  # diameter


def draw_track(ax: plt.Axes, track: Track, center: tuple[float, float], box: tuple[float, float],
               style: Style) -> None:
    """Draw a track as large as fits in a box, with an arrow from a dot at the start line in the driving direction."""
    low, high = track.centerline.min(axis=0), track.centerline.max(axis=0)
    scale = np.min((np.array(box) - style.road - style.edge) / (high - low))
    middle = (track.centerline - (low + high) / 2) * scale + np.array(center)
    left, right = middle + track.normal * style.road / 2, middle - track.normal * style.road / 2
    left, right, middle = (np.vstack([line, line[:1]]) for line in (left, right, middle))
    pt = 72 / ax.figure.dpi  # points per pixel, as line widths are in points
    road = np.stack([left[:-1], left[1:], right[1:], right[:-1]], axis=1)
    ax.add_collection(PolyCollection(road, array=track.curvature, cmap=CURVATURE, norm=Normalize(-LIMIT, LIMIT),
                                     antialiased=False, linewidth=0.3 * pt, edgecolor="face", zorder=1))
    for edge in (left, right):
        ax.fill(*edge.T, facecolor="none", edgecolor="k", lw=style.edge * pt, joinstyle="round", zorder=2)

    # The arrow bends with the road, so that it stays between the edges.
    distance = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))])

    def along(d: float | np.ndarray) -> np.ndarray:
        return np.stack([np.interp(d, distance, middle[:, 0]), np.interp(d, distance, middle[:, 1])], axis=-1)

    corner = 0.08 * style.head  # radius of the head's rounded corners
    base, tip = along(style.arrow - style.head + corner), along(style.arrow - 2 * corner)
    across = np.array([base[1] - tip[1], tip[0] - base[0]]) / np.linalg.norm(tip - base)
    half = style.head / 2 - corner
    ax.fill(*np.stack([tip, base + across * half, base - across * half]).T, facecolor="k", edgecolor="k",
            lw=2 * corner * pt, joinstyle="round", zorder=3)
    ax.plot(*along(np.linspace(0, style.arrow - style.head / 2, 30)).T, color="k", lw=style.stem * pt,
            solid_capstyle="butt", zorder=3)
    ax.plot(*middle[0], "o", color="k", ms=style.dot * pt, mew=0, zorder=3)


def picture(size: tuple[int, int], tracks: list[tuple[Track, tuple[float, float]]], box: tuple[float, float],
            style: Style, path: Path) -> None:
    """Draw tracks at their centers, in pixels from the bottom left, and save a picture of `size` pixels."""
    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor=BACKGROUND)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, size[0]), ylim=(0, size[1]))
    ax.axis("off")
    for track, center in tracks:
        draw_track(ax, track, center, box, style)
    fig.canvas.draw()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100 * OVERSAMPLE)
    plt.close(fig)
    Image.open(path).convert("RGB").resize(size, Image.Resampling.LANCZOS).save(path, optimize=True)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/track_previews")
    tracks = load_split("data/tracks/train.npz").tracks
    style = Style(road=19, edge=2.6, arrow=31, head=14, stem=4.7, dot=8.8)
    # Counterclockwise, with a variety of shapes. Their start lines, and that of the thumbnail's track, are on
    # fairly straight road, where the arrow stands out.
    eight = [tracks[i] for i in [728, 989, 244, 7, 405, 915, 542, 684]]
    grid = [(track, (165 + 290 * (n % 4), 459 - 288 * (n // 4))) for n, track in enumerate(eight)]
    picture((1200, 630), grid, (264, 264), style, out / "track_preview.png")
    picture((288, 216), [(tracks[459], (144, 108))], (268, 206), style, out / "track_thumbnail.png")
    row = [(track, (100 + 200 * n, 100)) for n, track in enumerate(eight)]
    picture((1600, 200), row, (186, 186), Style(road=16, edge=2.3, arrow=26, head=11.8, stem=4, dot=7.4),
            out / "track_banner.png")
