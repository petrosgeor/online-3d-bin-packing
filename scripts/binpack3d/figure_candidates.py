"""Draw the figure that explains how candidate placements are generated.

Run with ``uv run python scripts/binpack3d/figure_candidates.py`` (add
``--out <path>`` to choose the file; the suffix picks the format, e.g.
``.pdf`` or ``.png``).

The state is reached with three real environment steps: boxes A, B and C are
placed. The figure follows one item at one point, in three steps:

1. The point: a corner of a packed box (here C).
2. The four footprints: each corner of the item put on the point.
3. The four landings: each footprint drops onto the highest box below it.
   Each landing is drawn as a vertical cut through the middle of the
   footprint, seen from the front.

Every number drawn comes from the stage functions of ``binpack3d.env.candidates``.
Before drawing, the script checks the facts the figure shows and raises if one
fails.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
from torch import Tensor

from binpack3d import (
    BinPackingEnv,
    candidate_footprints,
    candidate_index_from_parts,
    corner_points,
    landing_heights,
    legal_candidates,
)

# The problem.
BIN_SIZE = (1.0, 1.0, 1.0)
TOLERANCE = 1e-4
MAX_ITEMS = 6
LOOKAHEAD = 2
SELECTION_WINDOW = 2

# The item sequence of the one episode, as (dx, dy, dz) in metres.
SEQUENCE = [
    (0.4, 0.5, 0.3),  # box A
    (0.4, 0.4, 0.2),  # box B
    (0.6, 0.25, 0.2),  # box C
    (0.3, 0.3, 0.2),  # the item the figure places
    (0.2, 0.4, 0.3),  # the second visible item, not used by the figure
    (0.1, 0.1, 0.1),  # not visible in the figure's state
]

# Corner code q = b1 + 2 * b2: the high-x side when b1 = 1, the high-y side
# when b2 = 1. Sources: 0 is the floor, s >= 1 is the box in row s - 1.
FLOOR, SOURCE_A, SOURCE_C = 0, 1, 3

# How A, B and C are placed, each as (source, source_corner, box_corner) of
# the head item. A: its low corner on the floor corner (0, 0). B: its low
# corner on A's corner (0.4, 0). C: its low-x, high-y corner on A's corner
# (0, 0.5), so it extends to +x and -y from there.
PLACEMENTS = {"A": (FLOOR, 0, 0), "B": (SOURCE_A, 1, 0), "C": (SOURCE_A, 2, 2)}

# The point the figure follows: C's high-x, high-y corner (0.6, 0.5).
POINT = (SOURCE_C, 3)
POINT_XY = (0.6, 0.5)

# What each footprint k rests on, and which boxes lie under it.
RESTS_ON = {0: "floor", 1: "floor", 2: "B", 3: "C"}
UNDER = {0: [], 1: [], 2: ["B"], 3: ["A", "B", "C"]}

# Corner k of the item, seen from above: k = b1 + 2 * b2 is on the high-x
# side when b1 = 1 and on the high-y side when b2 = 1. Corner k on the point
# means the item extends to the low side of the point on every axis whose bit
# of k is 1.
ITEM_CORNER_XY = {0: (0, 0), 1: (1, 0), 2: (0, 1), 3: (1, 1)}

BOX_NAMES = ["A", "B", "C"]
BOX_COLORS = {"A": "#8da0cb", "B": "#66c2a5", "C": "#fc8d62"}
ITEM_COLOR = "#e5c494"
# Where each box name is written in the top views: a part no footprint covers.
LABEL_AT = {"A": (0.15, 0.12), "B": (0.6, 0.1), "C": (0.15, 0.375)}


class FixedSequence:
    """An item generator that returns the same sequence for every episode."""

    def __init__(self, sizes: list[tuple[float, float, float]]) -> None:
        self.sizes = torch.tensor(sizes, dtype=torch.float32)

    def sample(self, num_items: int, rng: torch.Generator) -> Tensor:
        if num_items != len(self.sizes):
            raise ValueError(f"asked for {num_items} items, have {len(self.sizes)}")
        return self.sizes.clone()


def candidate(item: int, source: int, source_corner: int, box_corner: int) -> int:
    """The flat candidate index of one entry of the candidate table."""
    index = candidate_index_from_parts(
        torch.tensor(item),
        torch.tensor(source),
        torch.tensor(source_corner),
        torch.tensor(box_corner),
        SELECTION_WINDOW,
        MAX_ITEMS,
    )
    return int(index)


def require(condition: bool, message: str) -> None:
    """Raise when a fact the figure relies on does not hold."""
    if not condition:
        raise RuntimeError(f"the figure's state does not show: {message}")


def close(a: float | Tensor, b: float | Tensor) -> bool:
    """Two coordinates are equal up to half a lattice pitch."""
    return abs(float(a) - float(b)) <= TOLERANCE / 2


def rectangle(
    x_lo: float, y_lo: float, x_hi: float, y_hi: float, **style: object
) -> Rectangle:
    """A matplotlib rectangle from its low and high corner."""
    return Rectangle((x_lo, y_lo), x_hi - x_lo, y_hi - y_lo, **style)  # type: ignore[arg-type]


def lies_over(low_xy: Tensor, high_xy: Tensor, box: Tensor) -> bool:
    """Whether a footprint lies over ``box``, by the environment's own rule.

    It does exactly when landing on that box alone lifts the footprint off the
    floor, because every box top is above the floor.
    """
    boxes = torch.zeros(1, MAX_ITEMS, 6)
    boxes[0, 0] = box
    low_z = landing_heights(
        low_xy.view(1, 1, 2),
        high_xy.view(1, 1, 2),
        boxes,
        torch.tensor([1]),
        TOLERANCE,
    )
    return float(low_z[0, 0]) > TOLERANCE / 2


def build_state() -> BinPackingEnv:
    """Reset one bin and place A, B and C with three real steps."""
    env = BinPackingEnv(
        batch_size=1,
        bin_size=BIN_SIZE,
        max_items=MAX_ITEMS,
        lookahead=LOOKAHEAD,
        generator=FixedSequence(SEQUENCE),
        selection_window=SELECTION_WINDOW,
        tolerance=TOLERANCE,
    )
    env.reset()
    for source, source_corner, box_corner in PLACEMENTS.values():
        action = candidate(0, source, source_corner, box_corner)  # the head item
        env.step(torch.tensor([action]))
    return env


def setup_top_view(ax: Axes) -> None:
    ax.add_patch(rectangle(0, 0, 1, 1, fill=False, edgecolor="black", lw=1.2))
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def draw_boxes_top(ax: Axes, placed: Tensor, alpha: float) -> None:
    """The placed boxes seen from above, later boxes drawn over earlier ones."""
    for name, box in zip(BOX_NAMES, placed.tolist()):
        x_lo, y_lo, _, x_hi, y_hi, z_hi = box
        ax.add_patch(
            rectangle(
                x_lo,
                y_lo,
                x_hi,
                y_hi,
                facecolor=BOX_COLORS[name],
                edgecolor="black",
                lw=0.8,
                alpha=alpha,
            )
        )
        x, y = LABEL_AT[name]
        ax.text(x, y, f"{name}\ntop {z_hi:.1f}", ha="center", va="center", fontsize=7)


def draw_landing(
    ax: Axes,
    k: int,
    landed: list[float],
    y_cut: float,
    cut: list[tuple[str, list[float]]],
) -> None:
    """One footprint dropping onto what lies below it, in a cut at ``y_cut``."""
    for name, box in cut:
        x_lo, _, z_lo, x_hi, _, z_hi = box
        ax.add_patch(
            rectangle(
                x_lo,
                z_lo,
                x_hi,
                z_hi,
                facecolor=BOX_COLORS[name],
                edgecolor="black",
                lw=0.8,
            )
        )
        ax.text((x_lo + x_hi) / 2, (z_lo + z_hi) / 2, name, ha="center", fontsize=7)

    x_lo, _, z_lo, x_hi, _, z_hi = landed
    drop_from = 0.8
    ax.add_patch(
        rectangle(
            x_lo,
            drop_from,
            x_hi,
            drop_from + z_hi - z_lo,
            fill=False,
            ls="--",
            ec="gray",
        )
    )
    ax.annotate(
        "",
        xy=((x_lo + x_hi) / 2, z_hi + 0.01),
        xytext=((x_lo + x_hi) / 2, drop_from - 0.01),
        arrowprops={"arrowstyle": "->", "color": "gray"},
    )
    ax.add_patch(
        rectangle(x_lo, z_lo, x_hi, z_hi, facecolor=ITEM_COLOR, edgecolor="black")
    )
    ax.text((x_lo + x_hi) / 2, (z_lo + z_hi) / 2, f"{k}", ha="center", fontsize=7)

    ax.add_patch(rectangle(0, 0, 1, 1, fill=False, edgecolor="black", lw=1.2))
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.tick_params(labelsize=7)
    surface = "the floor" if RESTS_ON[k] == "floor" else RESTS_ON[k]
    if not UNDER[k]:
        reason = "nothing below"
    elif len(UNDER[k]) == 1:
        reason = f"only {UNDER[k][0]} below"
    else:
        reason = "highest of " + ", ".join(UNDER[k])
    ax.set_title(f"$k={k}$: rests on {surface}\nz = {z_lo:.1f}, {reason}", fontsize=7.5)
    ax.set_xlabel(f"x (m), cut at y = {y_cut:.2f}", fontsize=7)


def main(out: Path) -> None:
    env = build_state()
    obs = env.observation
    bin_size = env.bin_size
    boxes, count = obs.boxes, obs.count
    items = obs.items[:, :SELECTION_WINDOW]

    # The four stages, called one by one so that each panel can draw its own.
    points, live = corner_points(boxes, count, bin_size, TOLERANCE)
    low_xy, high_xy = candidate_footprints(points, items, TOLERANCE)
    low_z = landing_heights(low_xy, high_xy, boxes, count, TOLERANCE)
    candidates, valid = legal_candidates(
        low_xy, high_xy, low_z, items, live, count, bin_size, TOLERANCE
    )
    require(
        torch.equal(candidates, obs.candidates) and torch.equal(valid, obs.valid),
        "the four stages give the environment's own candidates",
    )

    # One bin: drop the batch axis.
    placed = boxes[0, : int(count[0])]  # (3, 6): A, B, C
    box_of = dict(zip(BOX_NAMES, placed))
    points, live = points[0], live[0]
    low_xy, high_xy, low_z = low_xy[0], high_xy[0], low_z[0]
    candidates, valid = candidates[0], valid[0]
    at_point = [candidate(0, *POINT, k) for k in range(4)]

    # The facts the figure shows.
    require(
        bool(live[POINT])
        and close(points[POINT][0], POINT_XY[0])
        and close(points[POINT][1], POINT_XY[1]),
        f"the point {POINT_XY} is a live corner of C",
    )
    cuts: dict[int, tuple[float, list[tuple[str, list[float]]]]] = {}
    for k, c in enumerate(at_point):
        require(bool(valid[c]), f"footprint k = {k} is a legal placement")
        rest = 0.0 if RESTS_ON[k] == "floor" else box_of[RESTS_ON[k]][5]
        require(close(low_z[c], rest), f"footprint k = {k} rests on {RESTS_ON[k]}")
        under = [
            name
            for name, box in box_of.items()
            if lies_over(low_xy[c], high_xy[c], box)
        ]
        require(under == UNDER[k], f"the boxes under footprint k = {k}")
        # The cut through the middle of the footprint shows the boxes whose
        # y-range contains it; it must show every box under the footprint.
        y_cut = float(low_xy[c, 1] + high_xy[c, 1]) / 2
        in_cut = [
            (name, box.tolist())
            for name, box in box_of.items()
            if float(box[1]) < y_cut < float(box[4])
        ]
        require(
            set(under) <= {name for name, _ in in_cut},
            f"the cut for k = {k} shows every box under the footprint",
        )
        cuts[k] = (y_cut, in_cut)

    fig = plt.figure(figsize=(7.0, 6.0), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=[1.3, 1.0])
    top = fig.add_subfigure(grid[0])
    bottom = fig.add_subfigure(grid[1])
    ax_item, ax_point, ax_footprints = top.subplots(1, 3, width_ratios=[0.55, 1.0, 1.0])

    # 0. The item, seen from above, with its four corners numbered.
    dx, dy, dz = items[0, 0].tolist()
    ax_item.add_patch(
        rectangle(0, 0, dx, dy, facecolor=ITEM_COLOR, edgecolor="black", lw=1.0)
    )
    for k, (b1, b2) in ITEM_CORNER_XY.items():
        x, y = b1 * dx, b2 * dy
        ax_item.scatter(x, y, s=14, color="black", zorder=3)
        ax_item.text(
            x + (0.04 if b1 else -0.04),
            y + (0.04 if b2 else -0.04),
            f"$k={k}$",
            ha="left" if b1 else "right",
            va="bottom" if b2 else "top",
            fontsize=7,
        )
    ax_item.text(
        dx / 2,
        -0.2,
        f"{dx:.1f} × {dy:.1f} m,\nheight {dz:.1f} m",
        ha="center",
        va="top",
        fontsize=7,
    )
    ax_item.set_xlim(-0.2, dx + 0.2)
    ax_item.set_ylim(-0.45, dy + 0.2)
    ax_item.set_aspect("equal")
    ax_item.axis("off")
    ax_item.set_title("The item to place\n(seen from above)", fontsize=8)

    # 1. The point: a corner of a packed box. The other live corners are
    # points too; the figure follows one.
    setup_top_view(ax_point)
    draw_boxes_top(ax_point, placed, alpha=0.8)
    ax_point.scatter(*points[live].T, s=12, color="gray", zorder=3)
    ax_point.scatter(*POINT_XY, marker="*", s=160, color="black", zorder=4)
    ax_point.annotate(
        "corner of C",
        xy=POINT_XY,
        xytext=(0.68, 0.72),
        fontsize=7,
        arrowprops={"arrowstyle": "->", "lw": 0.8},
    )
    ax_point.set_title(
        "1. A corner of a packed box\ngives a point ★ (gray: other corners)",
        fontsize=8,
    )

    # 2. The four footprints: corner k of the item put on the point.
    setup_top_view(ax_footprints)
    draw_boxes_top(ax_footprints, placed, alpha=0.3)
    for k, c in enumerate(at_point):
        x_lo, y_lo = low_xy[c].tolist()
        x_hi, y_hi = high_xy[c].tolist()
        ax_footprints.add_patch(
            rectangle(
                x_lo,
                y_lo,
                x_hi,
                y_hi,
                facecolor=ITEM_COLOR,
                edgecolor="black",
                lw=1.0,
                alpha=0.85,
            )
        )
        ax_footprints.text(
            (x_lo + x_hi) / 2,
            (y_lo + y_hi) / 2 + 0.06,
            f"$k={k}$",
            ha="center",
            va="center",
            fontsize=7,
        )
    for y_cut in sorted({y for y, _ in cuts.values()}):
        ax_footprints.plot(
            [0.3, 0.9], [y_cut, y_cut], ls=":", color="dimgray", lw=0.9, zorder=4
        )
    ax_footprints.scatter(*POINT_XY, marker="*", s=160, color="black", zorder=5)
    ax_footprints.set_title(
        "2. Corner $k$ of the item on ★\ngives footprint $k$ (dotted: cuts below)",
        fontsize=8,
    )

    # 3. The four landings.
    landing_axes = bottom.subplots(1, 4, sharey=True)
    for k, ax in enumerate(landing_axes):
        y_cut, in_cut = cuts[k]
        draw_landing(ax, k, candidates[at_point[k]].tolist(), y_cut, in_cut)
    landing_axes[0].set_ylabel("z (m)", fontsize=8)
    bottom.suptitle(
        "3. Each footprint drops until it rests on the highest box below it "
        "(vertical cut through the footprint, seen from the front)",
        fontsize=8,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("figures/binpack3d/candidate_generation.pdf")
    )
    main(parser.parse_args().out)
