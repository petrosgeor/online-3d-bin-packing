"""Plot the completed shape-shift results.

Run with ``uv run python experiments/distribution_shift/figure.py``.
"""

from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from numpy.typing import NDArray
from summarize import BETAS, POLICIES, load_result

OUTPUT = Path("figures/binpack3d/distribution_shift/shape-shift.png")
STYLES = {
    "standalone": ("Base policy", "#525960", "s", 5),
    "l1-h0": ("One-step planning", "#14796e", "^", 6),
    "l3-h0": ("Depth-3 search", "#1666a5", "o", 8),
    "l1-h7": ("7-step rollout", "#c4511c", "D", 4.5),
}


def draw_box(ax: Axes, beta: float) -> None:
    """Show how beta changes the aspect ratios of one example box."""
    sides = np.array([0.34, 0.22, 0.15])
    geometric_mean = sides.prod() ** (1 / 3)
    dimensions = geometric_mean * (sides / geometric_mean) ** beta
    azimuth, elevation = np.deg2rad([32, 23])
    projection = np.array(
        [
            [np.cos(azimuth), np.sin(azimuth), 0],
            [
                -np.sin(azimuth) * np.sin(elevation),
                np.cos(azimuth) * np.sin(elevation),
                np.cos(elevation),
            ],
        ]
    )
    drawing = DrawingArea(44, 36)
    vertices = {
        corner: [22, 18] + 78 * (projection @ ((np.array(corner) - 0.5) * dimensions))
        for corner in product((0, 1), repeat=3)
    }
    for corner, (x0, y0) in vertices.items():
        for axis in range(3):
            if corner[axis]:
                continue
            neighbor = corner[:axis] + (1,) + corner[axis + 1 :]
            x1, y1 = vertices[neighbor]
            hidden = (0, 1, 0) in (corner, neighbor)
            drawing.add_artist(
                Line2D(
                    (x0, x1),
                    (y0, y1),
                    linewidth=0.75 if hidden else 1,
                    color="#a6afb9" if hidden else "#394654",
                    linestyle=(0, (2, 1.6)) if hidden else "-",
                    solid_capstyle="round",
                    zorder=1 if hidden else 2,
                )
            )
    ax.add_artist(
        AnnotationBbox(
            drawing,
            (beta, 0),
            xycoords=ax.get_xaxis_transform(),
            xybox=(0, -39),
            boxcoords="offset points",
            frameon=False,
            annotation_clip=False,
        )
    )


def fills(beta: str, policy: str) -> list[float]:
    result = load_result(beta, policy)
    if result is None:
        raise ValueError(f"Missing result for beta={beta}, policy={policy}")
    if result.full_list_count:
        raise ValueError(
            f"{result.path}: {result.full_list_count} capacity terminations"
        )
    return result.fills


def plot_panel(
    ax: Axes,
    betas: NDArray[np.float64],
    data: NDArray[np.float64],
    policies: tuple[str, ...],
    title: str,
    ticks: range,
) -> None:
    ax.set_title(title, fontsize=12, pad=12)
    ax.set_ylim(ticks[0], ticks[-1])
    ax.set_yticks(ticks)
    ax.set_xlim(-0.07, 1.82)
    ax.set_xticks(betas, [f"{beta:g}" for beta in betas])
    ax.set_xlabel(r"Shape parameter $\beta$", labelpad=47)
    for beta in betas:
        draw_box(ax, float(beta))
    ax.tick_params(length=0, pad=6)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.grid(axis="y", color="#dce0e4", linewidth=0.7)
    ax.axvline(1, color="#858b92", linestyle=(0, (4, 4)), linewidth=1.1)

    for policy, means in zip(policies, data, strict=True):
        label, color, marker, size = STYLES[policy]
        open_marker = policy == "l3-h0"
        ax.plot(
            betas,
            means,
            color=color,
            marker=marker,
            markersize=size,
            markerfacecolor="white" if open_marker else color,
            markeredgewidth=1.5 if open_marker else 0.6,
            linewidth=1.9,
            label=label,
        )


def main() -> None:
    betas = np.array(BETAS, dtype=np.float64)
    fill_percent = 100 * np.array(
        [[fills(beta, policy) for beta in BETAS] for policy in POLICIES]
    )
    gains = fill_percent[1:] - fill_percent[0]
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": "#202833",
            "axes.edgecolor": "#9299a1",
            "xtick.color": "#37414c",
            "ytick.color": "#37414c",
        }
    )
    fig, (absolute, relative) = plt.subplots(1, 2, figsize=(11, 5.25))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.81, bottom=0.28, wspace=0.16)
    plot_panel(
        absolute,
        betas,
        fill_percent.mean(axis=2),
        POLICIES,
        "Mean fill (%)",
        range(62, 79, 2),
    )
    plot_panel(
        relative,
        betas,
        gains.mean(axis=2),
        POLICIES[1:],
        "Gain over the base policy (percentage points)",
        range(2, 9),
    )
    fig.legend(
        *absolute.get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.52, 0.995),
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=210, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


if __name__ == "__main__":
    main()
