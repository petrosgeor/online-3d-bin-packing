"""Draw how the learned policy fills one 3D bin, next to the random policy.

Run with ``uv run python experiments/selection_window/figure_episode.py``. Both policies play
sequence 0 of the evaluation set of ``runs/binpack3d/m-ablation-k6/m2``. The
figure shows the learned bin after 25%, 50%, 75% and 100% of its placements, and
the final random bin. Boxes are coloured by placement order (dark: early). It
goes to ``figures/binpack3d/m-ablation-k6/episode.{png,pdf}``.
"""

import json
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from jaxtyping import Float32, Int64
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from torch import Tensor

from binpack3d.env.environment import BinPackingEnv, Observation
from binpack3d.env.generators import UniformGenerator
from binpack3d.evaluation import EvaluationSet, evaluation_env
from binpack3d.policies import Policy
from binpack3d.policies.random import random_actions
from binpack3d.policy_iteration.acting import greedy_actions, one_step_scores
from binpack3d.policy_iteration.value import ValueNetwork

RUN_DIR = Path("runs/binpack3d/m-ablation-k6/m2")
OUT_DIR = Path("figures/binpack3d/m-ablation-k6")
FRACTIONS = [0.25, 0.5, 0.75, 1.0]
RANDOM_SEED = 0
SCORE_CHUNK = 1024


def sequence_zero_env(config: dict, device: str) -> BinPackingEnv:
    """A new environment that plays sequence 0 of the run's evaluation set."""
    eval_set = EvaluationSet(
        bin_size=tuple(config["bin_size"]),
        max_items=config["max_items"],
        generator=UniformGenerator(config["min_size"], config["max_size"]),
        seed=config["eval_seed"],
        num_bins=1,
        episodes_per_bin=1,
    )
    return evaluation_env(
        eval_set, config["lookahead"], config["selection_window"], device
    )


def play(env: BinPackingEnv, policy: Policy) -> tuple[Float32[Tensor, "n 6"], float]:
    """Play one episode; return the placed boxes and the fill.

    The boxes are in placement order, so the first n rows are the bin after n
    placements.
    """
    obs = env.reset()
    while not env.done.all():
        bins_indices: Int64[Tensor, " n"] = (~env.done).nonzero().flatten()
        obs, _, _ = env.step(policy(obs.subset(bins_indices)), bins_indices)
    count = int(env.observation.count[0])
    return env.observation.boxes[0, :count].cpu(), float(env.fill_ratio[0])


def box_faces(box: Float32[Tensor, " 6"]) -> list[list[tuple[float, float, float]]]:
    """The six faces of a box given as its low and high corner."""
    x0, y0, z0, x1, y1, z1 = box.tolist()
    return [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]


def draw_bin(
    ax, boxes: Float32[Tensor, "n 6"], total: int, bin_size, title: str
) -> None:
    """Draw the first boxes of a bin, coloured by placement order out of total."""
    faces, colors = [], []
    for order, box in enumerate(boxes):
        color = plt.cm.viridis(order / max(total - 1, 1))
        for face in box_faces(box):
            faces.append(face)
            colors.append(color)
    # One collection for all faces, so matplotlib sorts them together by depth.
    ax.add_collection3d(
        Poly3DCollection(faces, facecolors=colors, edgecolors="#222222", linewidths=0.3)
    )

    # The bin as its twelve edges.
    X, Y, Z = bin_size
    corners = [(x, y, z) for x in (0, X) for y in (0, Y) for z in (0, Z)]
    edges = [
        (a, b)
        for i, a in enumerate(corners)
        for b in corners[i + 1 :]
        if sum(p != q for p, q in zip(a, b, strict=True)) == 1
    ]
    ax.add_collection3d(Line3DCollection(edges, colors="#555555", linewidths=0.8))

    ax.set_xlim(0, X)
    ax.set_ylim(0, Y)
    ax.set_zlim(0, Z)
    ax.set_box_aspect(bin_size)
    ax.view_init(elev=25, azim=-60)
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = json.loads((RUN_DIR / "config.json").read_text())
    selection_window = config["selection_window"]

    network = ValueNetwork(
        config["lookahead"],
        selection_window,
        width=config["width"],
        num_layers=config["layers"],
        num_heads=config["num_heads"],
        feedforward_width=config["feedforward_width"],
    ).to(device)
    network.load_state_dict(
        torch.load(RUN_DIR / "network.pt", map_location=device, weights_only=True)
    )
    network.eval()

    learned_env = sequence_zero_env(config, device)

    def learned_policy(obs: Observation) -> Int64[Tensor, " n"]:
        scores = one_step_scores(
            network, obs, selection_window, learned_env.bin_size, SCORE_CHUNK
        )
        return greedy_actions(scores)

    learned_boxes, learned_fill = play(learned_env, learned_policy)
    random_policy = partial(
        random_actions, generator=torch.Generator().manual_seed(RANDOM_SEED)
    )
    random_boxes, random_fill = play(sequence_zero_env(config, device), random_policy)
    print(f"learned: {len(learned_boxes)} boxes, fill {learned_fill:.3f}")
    print(f"random:  {len(random_boxes)} boxes, fill {random_fill:.3f}")

    bin_size = tuple(config["bin_size"])
    fig = plt.figure(figsize=(16, 3.8))
    total = len(learned_boxes)
    for i, fraction in enumerate(FRACTIONS):
        n = round(fraction * total)
        ax = fig.add_subplot(1, 5, i + 1, projection="3d")
        title = f"Learned, {n} boxes"
        if fraction == 1.0:
            title += f" (fill {learned_fill:.2f})"
        draw_bin(ax, learned_boxes[:n], total, bin_size, title)
    ax = fig.add_subplot(1, 5, 5, projection="3d")
    draw_bin(
        ax,
        random_boxes,
        len(random_boxes),
        bin_size,
        f"Random, {len(random_boxes)} boxes (fill {random_fill:.2f})",
    )
    fig.suptitle(
        f"3D packing of one sequence, k = {config['lookahead']}, m = {selection_window}"
    )
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"episode.{suffix}", dpi=200, bbox_inches="tight")
    print(f"Saved {OUT_DIR}/episode.png and .pdf")


if __name__ == "__main__":
    main()
