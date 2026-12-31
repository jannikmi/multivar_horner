"""Draw the logo, the banner of the README and the social preview of the repository.

Reproduce the files in ``docs/_static/`` (from the root directory of the repository)::

    python -m pip install . matplotlib
    python -m scripts.logo

The logo is a simplified version of the factorisation tree in ``horner_factorisation.svg``:
the same variable (orange) is factored out repeatedly.

GitHub only allows maintainers to change the social preview:
upload ``social_preview.png`` in the settings of the repository after changing it.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from scripts.factorisation_diagram import FIGURE_PATH, SVG_STYLE, export_svg

OUTPUT_DIR = FIGURE_PATH.parent
DPI = 72  # of SVG files: 1 point = 1 unit

NAME = "multivar_horner"
DESCRIPTION = (
    "Fast and numerically stable evaluation\nof multivariate polynomials in Python"
)

TILE, FACTORED, REMAINING, BRANCH = "#1c2733", "#f47230", "#dfe6ec", "#8c9bab"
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


def draw_logo(ax, x, y, size):
    unit = size / 64
    draw_box(ax, x, y, size, size, 13 * unit, TILE)
    box = 13 * unit
    # the centers of the rows and columns
    centers = [(14 + 18 * i) * unit for i in range(3)]
    line = {"color": BRANCH, "lw": 2.6 * unit, "zorder": 2, "solid_joinstyle": "round"}

    def draw_node(column, row, color):
        draw_box(
            ax,
            x + centers[column] - box / 2,
            y + centers[row] - box / 2,
            box,
            box,
            3.2 * unit,
            color,
            zorder=3,
        )

    for i in range(2):
        here, below = centers[i], centers[i + 1]
        # the remaining summand
        ax.plot([x + here, x + centers[2]], [y + here, y + here], **line)
        # the polynomial which is multiplied by the variable
        ax.plot(
            [x + here, x + here, x + below], [y + here, y + below, y + below], **line
        )
        draw_node(i, i, FACTORED)
        draw_node(2, i, REMAINING)
    draw_node(2, 2, FACTORED)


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
