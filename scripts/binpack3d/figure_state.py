"""Draw the figure that shows what a state is: the packed boxes and the window.

Run with ``uv run python scripts/binpack3d/figure_state.py``. The state is
reached with ``NUM_PACKED`` real environment steps of the random policy.

Left: the bin with the packed boxes ``b^1 .. b^n``; the low and the high corner
of the last one are marked, the six coordinates that describe a packed box.
Right: the ``k`` boxes of the window ``q^1 .. q^k`` at the same scale, each
with its three sides, the only numbers that describe a box not yet placed.

The figure goes to ``figures/binpack3d/state.{png,pdf}``.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D

from binpack3d.env.environment import BinPackingEnv
from binpack3d.env.generators import UniformGenerator
from binpack3d.policies.random import random_actions

OUT_DIR = Path("figures/binpack3d")
BIN_SIZE = (1.2, 0.8, 1.0)
LOOKAHEAD = 4
NUM_PACKED = 3
MAX_ITEMS = 16  # storage only; the figure packs NUM_PACKED boxes
SEED = 0
GAP = 0.3  # metres between the bin and the window, and between window boxes

PACKED_COLORS = ["#8da0cb", "#66c2a5", "#fc8d62", "#e78ac3"]
WINDOW_COLOR = "#e5c494"


def box_faces(box: list[float]) -> list[list[tuple[float, float, float]]]:
    """The six faces of a box given as its low and high corner."""
    x0, y0, z0, x1, y1, z1 = box
    return [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]


def main() -> None:
    # The state: NUM_PACKED random placements in one bin.
    env = BinPackingEnv(
        batch_size=1,
        bin_size=BIN_SIZE,
        max_items=MAX_ITEMS,
        lookahead=LOOKAHEAD,
        selection_window=1,
        generator=UniformGenerator(min_size=0.1, max_size=0.4),
        seed=SEED,
        device="cpu",
    )
    rng = torch.Generator().manual_seed(SEED)
    obs = env.reset()
    for _ in range(NUM_PACKED):
        obs, _, _ = env.step(random_actions(obs, rng))
    packed: list[list[float]] = obs.boxes[0, :NUM_PACKED].tolist()
    window: list[list[float]] = obs.items[0].tolist()

    X, Y, Z = BIN_SIZE
    fig = plt.figure(figsize=(7, 3.4))
    # The scene is wide, so the axes fill the whole figure.
    ax = Axes3D(fig, rect=(0.0, 0.0, 1.0, 1.0))
    fig.add_axes(ax)
    # Draw in the order given by zorder: faces, then the corner marks, then text.
    ax.computed_zorder = False
    faces, colors = [], []

    # Left: the packed boxes b^1 .. b^n inside the bin.
    for i, box in enumerate(packed):
        faces += box_faces(box)
        colors += [PACKED_COLORS[i]] * 6
        x0, y0, _, x1, y1, z1 = box
        ax.text(
            (x0 + x1) / 2,
            (y0 + y1) / 2,
            z1 + 0.03,
            f"$b^{i + 1}$",
            ha="center",
            zorder=6,
        )
    corners = [(x, y, z) for x in (0, X) for y in (0, Y) for z in (0, Z)]
    edges = [
        (a, b)
        for i, a in enumerate(corners)
        for b in corners[i + 1 :]
        if sum(p != q for p, q in zip(a, b, strict=True)) == 1
    ]
    ax.add_collection3d(
        Line3DCollection(
            edges, colors="#555555", linewidths=0.8, clip_on=False, zorder=1
        )
    )

    # The six coordinates of the last packed box: its low and its high corner.
    low, high = packed[-1][:3], packed[-1][3:]
    ax.plot(
        [low[0], high[0]],
        [low[1], high[1]],
        [low[2], high[2]],
        linestyle="none",
        marker="o",
        markersize=3,
        color="black",
        clip_on=False,
        zorder=5,
    )
    ax.text(
        low[0],
        low[1],
        low[2],
        "low corner ",
        fontsize=7,
        ha="right",
        va="top",
        zorder=6,
    )
    ax.text(high[0], high[1], high[2] + 0.1, "high corner", fontsize=7, zorder=6)

    # Right: the window q^1 .. q^k, standing in a row beside the bin.
    x = X + 2 * GAP
    for j, (dx, dy, dz) in enumerate(window):
        faces += box_faces([x, 0.0, 0.0, x + dx, dy, dz])
        colors += [WINDOW_COLOR] * 6
        ax.text(x + dx / 2, dy / 2, dz + 0.03, f"$q^{j + 1}$", ha="center", zorder=6)
        ax.text(
            x + dx / 2,
            0.0,
            -0.1,
            f"{dx:.2f}" + r"$\times$" + f"{dy:.2f}" + r"$\times$" + f"{dz:.2f}",
            fontsize=7,
            ha="center",
        )
        x += dx + GAP

    # One collection for all faces, so matplotlib sorts them together by depth.
    ax.add_collection3d(
        Poly3DCollection(
            faces,
            facecolors=colors,
            edgecolors="#222222",
            linewidths=0.4,
            alpha=0.75,
            clip_on=False,
            zorder=2,
        )
    )
    ax.text(X / 2, Y, Z + 0.06, f"packed boxes $b_t$ ($t = {NUM_PACKED}$)", ha="center")
    ax.text(
        (X + 2 * GAP + x - GAP) / 2,
        0.0,
        0.6,
        f"window $q_t$ ($k = {LOOKAHEAD}$)",
        ha="center",
    )

    ax.set_xlim(0, x)
    ax.set_ylim(0, Y)
    ax.set_zlim(0, Z)
    ax.set_box_aspect((x, Y, Z), zoom=2)
    ax.view_init(elev=22, azim=-72)
    ax.set_axis_off()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"state.{suffix}", dpi=200)
    print(f"Saved {OUT_DIR}/state.png and .pdf")


if __name__ == "__main__":
    main()
