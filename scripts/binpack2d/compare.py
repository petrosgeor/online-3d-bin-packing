"""Compare a trained 2D value network against the uniformly random baseline.

Run with ``uv run python scripts/binpack2d/compare.py --run-name <name>``.
Reads ``eval/fill`` and ``network.pt`` from ``runs/binpack2d/<name>/``, evaluates
``random_actions`` on the same fixed evaluation set, prints paired metrics,
and writes two figures to ``figures/binpack2d/<name>/``:

1. ``learning_curve.{png,pdf}``: ``eval/fill`` across training rounds
   against the uniformly random baseline.
2. ``episodes.{png,pdf}``: side-by-side final packings of paired
   evaluation episodes under the random and learned policies.
"""

import argparse
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from jaxtyping import Float32, Int64
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch import Tensor

from binpack2d.env.environment import BinPackingEnv, Observation
from binpack2d.env.generators import UniformGenerator
from binpack2d.evaluation import EvaluationSet, evaluate
from binpack2d.policies import Policy
from binpack2d.policies.random import random_actions
from binpack2d.policy_iteration.acting import greedy_actions, one_step_scores
from binpack2d.policy_iteration.value import ValueNetwork

# Problem and evaluation settings matching scripts/binpack2d/train.py.
HEIGHT = 30
WIDTH = 30
MIN_SIZE = 2
MAX_SIZE = 6
LOOKAHEAD = 3
SELECTION_WINDOW = 1
EVAL_BINS = 32
EVAL_EPISODES_PER_BIN = 8
EVAL_SEED = 1_000_000
SCORE_CHUNK = 2048

# Qualitative palette for distinct placed rectangles.
PALETTE = [
    "#4e79a7",
    "#f28e2b",
    "#e15759",
    "#76b7b2",
    "#59a14f",
    "#edc948",
    "#b07aa1",
    "#ff9da7",
    "#9c755f",
    "#bab0ac",
    "#6b9ac4",
    "#d4a6c8",
]


def load_eval_curve(run_dir: Path) -> tuple[list[int], list[float]]:
    """Read ``eval/fill`` scalars from the TensorBoard events in ``run_dir``.

    Raises:
        ValueError: if no ``eval/fill`` events are found.
    """
    accumulator = EventAccumulator(str(run_dir))
    accumulator.Reload()
    scalar_tags: list[str] = accumulator.Tags().get("scalars", [])
    if "eval/fill" not in scalar_tags:
        raise ValueError(f"no 'eval/fill' scalars found in {run_dir}")
    events = accumulator.Scalars("eval/fill")
    rounds = [int(event.step) for event in events]
    fills = [float(event.value) for event in events]
    return rounds, fills


def record_episodes(
    eval_set: EvaluationSet,
    policy: Policy,
    num_episodes: int,
    lookahead: int,
    selection_window: int,
    device: str | torch.device,
) -> list[tuple[list[tuple[int, int, int, int]], float]]:
    """Play ``policy`` on the first ``num_episodes`` sequences of ``eval_set``.

    Returns one ``(placements, fill_ratio)`` pair per episode, where each
    placement is ``(row, col, height, width)`` in placement order.
    """
    env = BinPackingEnv(
        batch_size=num_episodes,
        height=eval_set.height,
        width=eval_set.width,
        lookahead=lookahead,
        selection_window=selection_window,
        generator=eval_set.generator,
        seed=eval_set.seed,
        device=device,
    )
    placements: list[list[tuple[int, int, int, int]]] = [
        [] for _ in range(num_episodes)
    ]

    obs = env.reset()
    while not env.done.all():
        active: Int64[Tensor, " n"] = (~env.done).nonzero().flatten()
        actions: Int64[Tensor, "n 3"] = policy(obs.subset(active))

        active_cpu = active.cpu().tolist()
        actions_cpu = actions.cpu().tolist()
        items_cpu = obs.items.cpu()
        for bin_idx, (item_idx, row, col) in zip(active_cpu, actions_cpu, strict=True):
            height = int(items_cpu[bin_idx, item_idx, 0].item())
            width = int(items_cpu[bin_idx, item_idx, 1].item())
            placements[bin_idx].append((row, col, height, width))

        obs, _, _ = env.step(actions, active)

    final_fills: Float32[Tensor, " num_episodes"] = env.fill_ratio.cpu()
    return [(placements[b], float(final_fills[b].item())) for b in range(num_episodes)]


def plot_learning_curve(
    rounds: list[int],
    eval_fills: list[float],
    random_mean: float,
    random_std: float,
    lookahead: int,
    selection_window: int,
    out_dir: Path,
) -> None:
    """Save the learning curve with the random baseline as PNG and PDF."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    ax.plot(
        rounds,
        eval_fills,
        marker="o",
        linewidth=2.0,
        markersize=5.0,
        color="#1f77b4",
        label=f"Learned policy (final: {eval_fills[-1]:.3f})",
    )
    ax.axhline(
        random_mean,
        linestyle="--",
        linewidth=1.8,
        color="#d62728",
        label=f"Random baseline ({random_mean:.3f} ± {random_std:.3f})",
    )
    ax.axhspan(
        random_mean - random_std,
        random_mean + random_std,
        color="#d62728",
        alpha=0.12,
    )

    ax.set_title(
        f"2D Online Bin Packing (30×30, sides 2–6, k = {lookahead}, m = {selection_window})"
    )
    ax.set_xlabel("Training round")
    ax.set_ylabel("Mean fill ratio (256 eval episodes)")
    ax.set_xlim(min(rounds), max(rounds))
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(
            out_dir / f"learning_curve.{suffix}",
            dpi=200,
            bbox_inches="tight",
        )
    plt.close(fig)


def draw_bin(
    ax: Axes,
    placements: list[tuple[int, int, int, int]],
    height: int,
    width: int,
    title: str,
) -> None:
    """Draw a single packed 2D bin with distinct colored rectangles."""
    ax.set_facecolor("#f3f3f3")
    for idx, (row, col, item_h, item_w) in enumerate(placements):
        rect = Rectangle(
            (col, row),
            item_w,
            item_h,
            facecolor=PALETTE[idx % len(PALETTE)],
            edgecolor="#1e1e1e",
            linewidth=0.65,
            alpha=0.92,
        )
        ax.add_patch(rect)

    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10.5, pad=6)
    for spine in ax.spines.values():
        spine.set_linewidth(1.1)
        spine.set_color("#333333")


def plot_episode_comparison(
    random_episodes: list[tuple[list[tuple[int, int, int, int]], float]],
    learned_episodes: list[tuple[list[tuple[int, int, int, int]], float]],
    height: int,
    width: int,
    out_dir: Path,
) -> None:
    """Save side-by-side final packings for paired random vs. learned episodes."""
    num_episodes = len(random_episodes)
    fig, axes = plt.subplots(
        num_episodes,
        2,
        figsize=(7.6, 3.6 * num_episodes),
        squeeze=False,
    )

    for row_idx in range(num_episodes):
        rand_boxes, rand_fill = random_episodes[row_idx]
        learned_boxes, learned_fill = learned_episodes[row_idx]

        draw_bin(
            axes[row_idx, 0],
            rand_boxes,
            height,
            width,
            f"Episode {row_idx + 1} — Random ({rand_fill:.1%}, {len(rand_boxes)} items)",
        )
        draw_bin(
            axes[row_idx, 1],
            learned_boxes,
            height,
            width,
            f"Episode {row_idx + 1} — Learned ({learned_fill:.1%}, {len(learned_boxes)} items)",
        )

    fig.suptitle(
        "Paired Evaluation Episodes: Random vs. Learned Policy (30×30, sides 2–6)",
        fontsize=12,
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    for suffix in ("png", "pdf"):
        fig.savefig(
            out_dir / f"episodes.{suffix}",
            dpi=200,
            bbox_inches="tight",
        )
    plt.close(fig)


def main(
    run_name: str,
    lookahead: int,
    selection_window: int,
    num_episodes: int,
    random_seed: int,
    out_dir: Path | None,
) -> None:
    """Evaluate a trained run against random_actions and save both figures."""
    if num_episodes < 1:
        raise ValueError(f"num_episodes must be at least 1, got {num_episodes}")

    run_dir = Path("runs") / "binpack2d" / run_name
    weights_path = run_dir / "network.pt"
    if not weights_path.is_file():
        raise FileNotFoundError(f"weights not found at {weights_path}")

    target_dir = (
        out_dir if out_dir is not None else Path("figures/binpack2d") / run_name
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    eval_set = EvaluationSet(
        height=HEIGHT,
        width=WIDTH,
        generator=UniformGenerator(min_size=MIN_SIZE, max_size=MAX_SIZE),
        seed=EVAL_SEED,
        num_bins=EVAL_BINS,
        episodes_per_bin=EVAL_EPISODES_PER_BIN,
    )

    network = ValueNetwork(lookahead).to(device)
    network.load_state_dict(
        torch.load(weights_path, map_location=device, weights_only=True)
    )
    network.eval()

    def learned_policy(obs: Observation) -> Int64[Tensor, "B 3"]:
        return greedy_actions(one_step_scores(network, obs, SCORE_CHUNK))

    random_policy_eval = partial(
        random_actions, generator=torch.Generator().manual_seed(random_seed)
    )
    random_policy_vis = partial(
        random_actions, generator=torch.Generator().manual_seed(random_seed)
    )

    # Full paired evaluation on eval_set.
    random_fills: Float32[Tensor, " n"] = evaluate(
        eval_set, random_policy_eval, lookahead, selection_window, device
    )
    learned_fills: Float32[Tensor, " n"] = evaluate(
        eval_set, learned_policy, lookahead, selection_window, device
    )
    diff: Float32[Tensor, " n"] = learned_fills - random_fills

    random_mean = float(random_fills.mean().item())
    random_std = float(random_fills.std().item())
    learned_mean = float(learned_fills.mean().item())
    learned_std = float(learned_fills.std().item())
    gain_mean = float(diff.mean().item())
    gain_std = float(diff.std().item())
    win_rate = float((diff > 0).float().mean().item())

    print(
        f"Evaluation set: {eval_set.num_episodes} paired episodes "
        f"(30x30, sides 2-6, k={lookahead}, m={selection_window})"
    )
    print(f"  Random  : {random_mean:.4f} ± {random_std:.4f}")
    print(f"  Learned : {learned_mean:.4f} ± {learned_std:.4f}")
    print(
        f"  Gain    : {gain_mean:+.4f} ± {gain_std:.4f} (learned > random: {win_rate:.1%})"
    )

    # Figure 1: learning curve.
    rounds, eval_fills = load_eval_curve(run_dir)
    plot_learning_curve(
        rounds,
        eval_fills,
        random_mean,
        random_std,
        lookahead,
        selection_window,
        target_dir,
    )

    # Figure 2: paired episode packings.
    random_episodes = record_episodes(
        eval_set, random_policy_vis, num_episodes, lookahead, selection_window, device
    )
    learned_episodes = record_episodes(
        eval_set, learned_policy, num_episodes, lookahead, selection_window, device
    )
    plot_episode_comparison(
        random_episodes, learned_episodes, HEIGHT, WIDTH, target_dir
    )
    print(f"Saved figures to {target_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--lookahead", type=int, default=LOOKAHEAD)
    parser.add_argument("--selection-window", type=int, default=SELECTION_WINDOW)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    main(
        args.run_name,
        args.lookahead,
        args.selection_window,
        args.episodes,
        args.random_seed,
        args.out_dir,
    )
