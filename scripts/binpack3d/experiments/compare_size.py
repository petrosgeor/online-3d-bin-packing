"""Plot the learning curves of two network sizes at m = 1 against the random policy.

Run with ``uv run python scripts/binpack3d/experiments/compare_size.py``. Reads ``eval/fill``
of the small network (``m-ablation-k6/m1``) and the larger one
(``size-ablation-k6-m1/d128-l4``), evaluates ``random_actions`` on the same
evaluation set, and writes ``figures/binpack3d/size-ablation-k6-m1/curves.{png,pdf}``.
"""

import json
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from binpack3d.env.generators import UniformGenerator
from binpack3d.evaluation import EvaluationSet, evaluate
from binpack3d.policies.random import random_actions

RUN_DIRS = [
    Path("runs/binpack3d/m-ablation-k6/m1"),
    Path("runs/binpack3d/size-ablation-k6-m1/d128-l4"),
]
OUT_DIR = Path("figures/binpack3d/size-ablation-k6-m1")
RANDOM_SEED = 0


def load_eval_curve(run_dir: Path) -> tuple[list[int], list[float]]:
    """Read the ``eval/fill`` scalars that training wrote to ``run_dir``."""
    accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    events = accumulator.Scalars("eval/fill")
    return [event.step for event in events], [event.value for event in events]


def random_fill(config: dict, device: str) -> float:
    """Mean fill of the random policy on the evaluation set the run used."""
    eval_set = EvaluationSet(
        bin_size=tuple(config["bin_size"]),
        max_items=config["max_items"],
        generator=UniformGenerator(config["min_size"], config["max_size"]),
        seed=config["eval_seed"],
        num_bins=config["eval_bins"],
        episodes_per_bin=config["eval_episodes_per_bin"],
    )
    policy = partial(
        random_actions, generator=torch.Generator().manual_seed(RANDOM_SEED)
    )
    result = evaluate(
        eval_set, policy, config["lookahead"], config["selection_window"], device
    )
    return result.fill.mean().item()


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    configs = [json.loads((d / "config.json").read_text()) for d in RUN_DIRS]
    fig, ax = plt.subplots(figsize=(6, 4))

    for run_dir, config in zip(RUN_DIRS, configs, strict=True):
        rounds, fills = load_eval_curve(run_dir)
        label = f"width {config['width']}, {config['layers']} layers"
        print(f"{label}: {fills[-1]:.3f} at round {rounds[-1]}")
        ax.plot(rounds, fills, label=label)

    baseline = random_fill(configs[0], device)
    print(f"random: {baseline:.3f}")
    ax.axhline(baseline, color="#d62728", linestyle="--", label="Random")

    first = configs[0]
    episodes = first["eval_bins"] * first["eval_episodes_per_bin"]
    ax.set_title(
        f"Network size, k = {first['lookahead']}, m = {first['selection_window']}"
    )
    ax.set_xlabel("Training round")
    ax.set_ylabel(f"Mean fill ratio ({episodes} episodes)")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right")
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"curves.{suffix}", dpi=200, bbox_inches="tight")
    print(f"Saved {OUT_DIR}/curves.png and .pdf")


if __name__ == "__main__":
    main()
