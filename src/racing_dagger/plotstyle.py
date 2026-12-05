"""The shared look of every figure, sized to be read comfortably on a desktop.

The figures are shown at the width of a desktop text column: about 740 CSS px
on the website, a little more in a GitHub README. A figure W inches wide shows
text of s points at s * 740 / (72 * W) px, so figures are drawn WIDTH inches
wide with no text smaller than SMALL points: about 13 px, beside 16 px body
text. A panel grid has at most three or four panels per row. On a phone the
same figure is about half that size, to be zoomed into.

`setup()` sets matplotlib's defaults, including the font, so that a figure looks
the same whatever matplotlibrc the machine has. `save()` writes a figure and
warns about text that would be small on a desktop, overlaps other text, or is
cut off at the figure's edge.
"""

from __future__ import annotations

import itertools
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

WIDTH = 10.0  # inches, the width of every figure
DPI = 160
SMALL = 13  # points: tick labels, legends, notes
FONT = 14  # points: axis labels and panel titles
TITLE = 15  # points: figure titles

COLUMN_PX = 740  # CSS px a figure is shown at on a desktop
MIN_PX = 12.5  # warn below this text size on a desktop


def setup() -> None:
    """Set matplotlib's defaults for every figure of the project."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": FONT,
        "axes.titlesize": FONT,
        "axes.labelsize": FONT,
        "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL,
        "legend.fontsize": SMALL,
        "legend.title_fontsize": SMALL,
        "figure.titlesize": TITLE,
        "figure.dpi": 100,
        "savefig.dpi": DPI,
        "text.hinting": "force_autohint",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
    })


def wrap(text: str, width: int = 95) -> str:
    """Wrap each line of a title or note to about `width` characters, the most a WIDTH-wide figure fits."""
    return "\n".join(textwrap.fill(line, width, break_on_hyphens=False) if line else "" for line in text.split("\n"))


def column_px(points: float, width_in: float = WIDTH) -> float:
    """CSS px that text of `points` shows at in a desktop column, in a figure `width_in` inches wide.

    A figure wider than the column is scaled down to it; a narrower one is shown at its own size.
    """
    shown = min(width_in * DPI, COLUMN_PX)
    return points * shown / (72 * width_in)


def _drawn_texts(fig):
    """Every piece of text the figure draws, with the renderer that drew it."""
    drawn = []
    original = matplotlib.text.Text.draw

    def record(self, renderer):
        original(self, renderer)
        if self.get_visible() and self.get_text().strip() and self.get_alpha() != 0:
            drawn.append(self)

    matplotlib.text.Text.draw = record
    try:
        fig.canvas.draw()
    finally:
        matplotlib.text.Text.draw = original
    return drawn, fig.canvas.get_renderer()


def check(fig, width_in: float | None = None, cropped: bool = False) -> list[str]:
    """Describe text in `fig` that is small on a desktop, overlaps other text, or leaves the figure."""
    texts, renderer = _drawn_texts(fig)
    fw, fh = fig.bbox.width, fig.bbox.height
    width_in = width_in or fig.get_figwidth()
    small, problems, boxes = {}, [], []
    for t in texts:
        bb = t.get_window_extent(renderer)
        if bb.width == 0 or bb.height == 0:
            continue
        px = column_px(t.get_fontsize(), width_in)
        label = t.get_text().replace("\n", " ")[:50]
        if px < MIN_PX:
            small.setdefault(round(px, 1), []).append(label)
        if not cropped and (bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fw + 1 or bb.y1 > fh + 1):
            problems.append(f"cut off at the figure's edge: {label!r}")
        boxes.append((bb, label))
    for px, labels in sorted(small.items()):
        problems.append(f"{len(labels)} texts at {px} px on a desktop, e.g. {labels[:3]}")
    for (a, la), (b, lb) in itertools.combinations(boxes, 2):
        inter_w = min(a.x1, b.x1) - max(a.x0, b.x0)
        inter_h = min(a.y1, b.y1) - max(a.y0, b.y0)
        if inter_w > 1 and inter_h > 1 and inter_w * inter_h > 0.1 * min(a.width * a.height, b.width * b.height):
            problems.append(f"overlap: {la!r} and {lb!r}")
    return problems


def save(fig, path: Path | str, tight: bool = True, **kwargs) -> None:
    """Write `fig` to `path` at DPI on the project's background, and warn about text that would read badly.

    `tight` crops the figure to what is drawn, as `bbox_inches="tight"`. A cropped figure
    is narrower than it was drawn, so its text is judged at the width it is written at.
    """
    kwargs.setdefault("facecolor", SURFACE)
    if tight:
        kwargs.setdefault("bbox_inches", "tight")
        kwargs.setdefault("pad_inches", 0.08)
    fig.savefig(path, dpi=DPI, **kwargs)
    width_in = None
    if tight:
        from PIL import Image

        with Image.open(path) as im:
            width_in = im.width / DPI
        if width_in > WIDTH + 0.3:
            print(f"plotstyle: {path} is {width_in:.1f} in wide, more than {WIDTH} in", file=sys.stderr)
    for problem in check(fig, width_in, cropped=tight):
        print(f"plotstyle: {path}: {problem}", file=sys.stderr)


def legend_below(fig, handles=None, labels=None, gap: float = 0.05, **kwargs):
    """A figure legend under everything already drawn, x labels and supxlabel included.

    Constrained layout's `fig.legend(loc="outside lower center")` overlaps a supxlabel;
    this places the legend after the layout instead, and `save()`'s crop keeps it.
    """
    fig.canvas.draw()
    bottom = fig.get_tightbbox(fig.canvas.get_renderer()).y0  # inches
    kwargs.setdefault("frameon", False)
    if handles is not None:
        kwargs["handles"] = handles
    if labels is not None:
        kwargs["labels"] = labels
    return fig.legend(loc="upper center", bbox_to_anchor=(0.5, (bottom - gap) / fig.get_figheight()),
                      bbox_transform=fig.transFigure, **kwargs)
