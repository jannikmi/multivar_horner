"""Draw the diagram which explains the Horner factorisation in the README and the documentation.

Reproduce the figure (from the root directory of the repository)::

    python -m pip install . matplotlib
    python -m scripts.factorisation_diagram

The layout is specific to the example polynomial of the README. The amounts of multiplications are compared with
the ones of this package, so that the diagram can not get outdated unnoticed when the script is executed.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

from multivar_horner import HornerMultivarPolynomial, MultivarPolynomial

FIGURE_PATH = (
    Path(__file__).parent.parent / "docs" / "_static" / "horner_factorisation.svg"
)

COEFFICIENTS = [5.0, 1.0, 2.0, 3.0]
EXPONENTS = [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]]

X1, X2, X3 = "$x_1$", "$x_2$", "$x_3$"
# symbols instead of the values: the factorisation only depends on the exponents
C0, C1, C2, C3 = "$c_0$", "$c_1$", "$c_2$", "$c_3$"
MONOMIALS = [[C0], [C1, X1, X1, X1, X2], [C2, X1, X1, X3], [C3, X1, X2, X3]]
# what remains of the monomials in the factorisation, from the root to the deepest leaf
LEAVES = [[C0], [C3, X2, X3], [C2, X3], [C1, X2]]

BACKGROUND, TEXT, MUTED, LINE = "#ffffff", "#24292f", "#59636e", "#8c959f"
FACTORED, OTHER = ("#f47230", "#1f1300"), ("#eaeef2", TEXT)  # face and text color

WIDTH, HEIGHT = 9.4, 5.0  # inch, equal to the coordinates
BOX_WIDTH, BOX_HEIGHT, STEP = 0.46, 0.38, 0.64


def draw_factor(ax, x, y, label):
    face, color = FACTORED if label == X1 else OTHER
    ax.add_patch(
        FancyBboxPatch(
            (x - BOX_WIDTH / 2, y - BOX_HEIGHT / 2),
            BOX_WIDTH,
            BOX_HEIGHT,
            boxstyle="round,pad=0,rounding_size=0.08",
            facecolor=face,
            edgecolor="none",
            zorder=3,
        )
    )
    ax.text(x, y, label, color=color, ha="center", va="center_baseline", zorder=4)


def draw_times(ax, x, y):
    ax.text(
        x,
        y,
        r"$\times$",
        color=MUTED,
        fontsize=11,
        ha="center",
        va="center_baseline",
    )


def draw_product(ax, x, y, factors) -> int:
    """:return: the amount of multiplications"""
    for i, factor in enumerate(factors):
        draw_factor(ax, x + i * STEP, y, factor)
        if i > 0:
            draw_times(ax, x + (i - 0.5) * STEP, y)
    return len(factors) - 1


def draw_panel_text(ax, x, title, formula, num_multiplications):
    ax.text(x, 4.55, title, color=TEXT, fontsize=16, weight="bold", va="center")
    ax.text(x, 4.05, formula, color=MUTED, fontsize=12.5, va="center")
    ax.text(
        x,
        0.4,
        f"{num_multiplications} multiplications",
        color=TEXT,
        fontsize=16,
        weight="bold",
        va="center",
    )


def draw_canonical_form(ax, x) -> int:
    num_multiplications = 0
    for i, factors in enumerate(MONOMIALS):
        y = 3.3 - i * 0.7
        if i > 0:
            ax.text(x + 0.05, y, "+", color=MUTED, ha="center", va="center_baseline")
        num_multiplications += draw_product(ax, x + 0.55, y, factors)
    return num_multiplications


def draw_factorisation(ax, x) -> int:
    """every sum has two summands: a leaf (right) and x_1 times the remaining polynomial (below)"""
    num_multiplications = 0
    level_height, level_width = 0.8, 0.72
    *leaves, last_leaf = LEAVES
    for i, leaf in enumerate(leaves):
        x_sum, y_sum = x + 0.25 + i * level_width, 3.3 - i * level_height
        x_next, y_next = x_sum + level_width, y_sum - level_height
        x_leaf = x_sum + 1.35
        ax.plot([x_sum, x_leaf], [y_sum, y_sum], color=LINE, lw=1.6, zorder=1)
        ax.plot(
            [x_sum, x_sum, x_next],
            [y_sum, y_next, y_next],
            color=LINE,
            lw=1.6,
            zorder=1,
        )
        ax.add_patch(
            Circle((x_sum, y_sum), 0.17, facecolor=BACKGROUND, edgecolor=LINE, lw=1.6)
        )
        ax.text(x_sum, y_sum, "+", color=TEXT, ha="center", va="center_baseline")
        y_factor = y_sum - 0.44
        draw_factor(ax, x_sum, y_factor, X1)
        draw_times(ax, x_sum - STEP / 2, y_factor)
        num_multiplications += 1 + draw_product(ax, x_leaf, y_sum, leaf)
    return num_multiplications + draw_product(ax, x_next + 0.1, y_next, last_leaf)


def main():
    plt.rcParams.update(
        {
            # do not depend on the installed fonts
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "svg.fonttype": "path",
            "font.size": 14,
            # always create the same file
            "svg.hashsalt": "multivar_horner",
        }
    )
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(0, HEIGHT))
    ax.axis("off")
    # own background: legible independent of the color of the page
    ax.add_patch(
        FancyBboxPatch(
            (0.05, 0.05),
            WIDTH - 0.1,
            HEIGHT - 0.1,
            boxstyle="round,pad=0,rounding_size=0.15",
            facecolor=BACKGROUND,
            edgecolor="#d1d9e0",
        )
    )

    left, right = 0.45, 5.05
    num_canonical = draw_canonical_form(ax, left)
    num_horner = draw_factorisation(ax, right)
    assert num_canonical == MultivarPolynomial(COEFFICIENTS, EXPONENTS).num_ops
    assert num_horner == HornerMultivarPolynomial(COEFFICIENTS, EXPONENTS).num_ops

    draw_panel_text(
        ax,
        left,
        "Canonical form",
        r"$c_0 + c_1 x_1^3 x_2 + c_2 x_1^2 x_3 + c_3 x_1 x_2 x_3$",
        num_canonical,
    )
    draw_panel_text(
        ax,
        right,
        "Horner factorisation",
        r"$x_1 (x_1 (x_1 (c_1 x_2) + c_2 x_3) + c_3 x_2 x_3) + c_0$",
        num_horner,
    )
    ax.annotate(
        "",
        xy=(4.65, 2.3),
        xytext=(3.95, 2.3),
        arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 2, "mutation_scale": 20},
    )
    fig.savefig(FIGURE_PATH, transparent=True, metadata={"Date": None})
    # matplotlib writes trailing whitespace, which the pre-commit hooks do not allow
    lines = FIGURE_PATH.read_text(encoding="utf-8").splitlines()
    FIGURE_PATH.write_text(
        "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8"
    )
    print(f"saved the diagram in {FIGURE_PATH}")


if __name__ == "__main__":
    main()
