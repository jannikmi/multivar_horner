"""Draw the logo, the banner of the README and the social preview of the repository.

Reproduce the files in ``docs/_static/`` (from the root directory of the repository)::

    python -m pip install . matplotlib
    python -m scripts.logo

The logo shows the pattern of a multivariate Horner factorisation: different variables are factored out
of nested brackets, x_1(... x_2(...

GitHub only allows maintainers to change the social preview:
upload ``social_preview.png`` in the settings of the repository after changing it.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

from scripts.factorisation_diagram import FIGURE_PATH, SVG_STYLE, export_svg

OUTPUT_DIR = FIGURE_PATH.parent
DPI = 72  # of SVG files: 1 point = 1 unit

NAME = "multivar_horner"
DESCRIPTION = (
    "Fast and numerically stable evaluation\nof multivariate polynomials in Python"
)

TILE, FACTORED, BRACKET = "#1c2733", "#f47230", "#f0f6fc"
# background, border, name, description
LIGHT = ("#ffffff", "#d1d9e0", "#1c2733", "#59636e")
DARK = ("#0d1117", "#3d444d", "#f0f6fc", "#9198a1")


def new_canvas(width: int, height: int):
    """:return: a figure whose coordinates are pixels, with the origin in the upper left corner"""
    fig = plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def draw_box(ax, x, y, width, height, radius, color, border="none", zorder=1):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=color,
            edgecolor=border,
            zorder=zorder,
        )
    )


def draw_symbol(ax, symbol, x, y, height):
    """draws the symbol centered at the given point"""
    # the serifs keep the letters recognisable as variables. This font is part of matplotlib
    path = TextPath((0, 0), f"${symbol}$", size=100, prop={"math_fontfamily": "cm"})
    box = path.get_extents()
    scale = height / box.height
    transform = (
        Affine2D()
        .translate(-(box.x0 + box.x1) / 2, -(box.y0 + box.y1) / 2)
        .scale(scale, -scale)
        .translate(x, y)
    )
    ax.add_patch(
        PathPatch(
            transform.transform_path(path),
            facecolor=FACTORED,
            edgecolor=FACTORED,
            lw=0.13 * height,  # bold
            joinstyle="round",
            zorder=2,
        )
    )


def draw_bracket(ax, x, y, height):
    """draws an opening bracket. x is its leftmost point"""
    t = np.linspace(-1, 1, 40)
    ax.plot(
        x + 0.19 * height * t**2,
        y + height / 2 * t,
        color=BRACKET,
        lw=0.15 * height,
        solid_capstyle="round",
        zorder=2,
    )


def draw_logo(ax, x, y, size):
    unit = size / 64
    draw_box(ax, x, y, size, size, 13 * unit, TILE)
    # the second row is nested in the bracket of the first one
    for index, (left, top) in enumerate([(7, 6), (22, 34)], start=1):
        x_row, y_row = x + left * unit, y + top * unit
        draw_symbol(ax, "x", x_row + 7.5 * unit, y_row + 11 * unit, 13.5 * unit)
        # larger than usual: has to be legible in small sizes
        draw_symbol(ax, str(index), x_row + 19 * unit, y_row + 17.5 * unit, 11 * unit)
        draw_bracket(ax, x_row + 26.5 * unit, y_row + 12 * unit, 24 * unit)


def draw_lockup(ax, x, y, size, colors):
    """the logo with the name and the description next to it"""
    _, _, name_color, description_color = colors
    draw_logo(ax, x, y, size)
    x_text = x + 1.22 * size
    ax.text(
        x_text,
        y + 0.41 * size,
        NAME,
        color=name_color,
        fontsize=0.42 * size,
        weight="bold",
        va="baseline",
    )
    ax.text(
        x_text,
        y + 0.8 * size,
        DESCRIPTION,
        color=description_color,
        fontsize=0.165 * size,
        linespacing=1.35,
        va="center",
    )


def main():
    plt.rcParams.update(SVG_STYLE)

    fig, ax = new_canvas(64, 64)
    draw_logo(ax, 0, 0, 64)
    export_svg(fig, OUTPUT_DIR / "logo.svg")

    for name, colors in {"banner_light": LIGHT, "banner_dark": DARK}.items():
        fig, ax = new_canvas(960, 220)
        background, border, *_ = colors
        # own background: legible independent of the color of the page
        draw_box(ax, 1, 1, 958, 218, 14, background, border)
        draw_lockup(ax, 128, 40, 140, colors)
        export_svg(fig, OUTPUT_DIR / f"{name}.svg")

    fig, ax = new_canvas(1280, 640)
    draw_lockup(ax, 100, 212, 215, DARK)
    path = OUTPUT_DIR / "social_preview.png"
    fig.savefig(path, facecolor=DARK[0], dpi=DPI, metadata={"Software": None})
    print(f"saved {path}")


if __name__ == "__main__":
    main()
