"""Plot the learning curve of each 3D run against the random policy with the same m.

Run with ``uv run python scripts/binpack3d/experiments/compare.py``. For each run in
``runs/binpack3d/m-ablation-k6/`` it reads ``eval/fill`` from TensorBoard,
evaluates ``random_actions`` with the same selection window on the same
evaluation set, and draws one panel. The figure goes to
``figures/binpack3d/m-ablation-k6/curves.{png,pdf}``, and ``curves.json`` next to it
records what was compared and the final numbers.
"""

import json
from datetime import date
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

EXPERIMENT_DIR = Path("runs/binpack3d/m-ablation-k6")
RUNS = ["m1", "m2", "m3"]
OUT_DIR = Path("figures/binpack3d/m-ablation-k6")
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
    if result.full_list.any():
        raise RuntimeError("an episode ended with a full box list")
    return result.fill.mean().item()


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    configs = [
        json.loads((EXPERIMENT_DIR / run / "config.json").read_text()) for run in RUNS
    ]
    fig, axes = plt.subplots(1, len(RUNS), figsize=(13, 4), sharey=True)
    results = {}

    for ax, run, config in zip(axes, RUNS, configs, strict=True):
        run_dir = EXPERIMENT_DIR / run
        rounds, fills = load_eval_curve(run_dir)
        baseline = random_fill(config, device)
        m = config["selection_window"]
        print(
            f"m = {m}: learned {fills[-1]:.3f} (round {rounds[-1]}), random {baseline:.3f}"
        )

        results[run] = {
            "run_dir": str(run_dir),
            "selection_window": m,
            "learned_fill": round(fills[-1], 4),
            "learned_round": rounds[-1],
            "random_fill": round(baseline, 4),
        }

        ax.plot(rounds, fills, color="#1f77b4", label="Learned")
        ax.axhline(baseline, color="#d62728", linestyle="--", label="Random")
        ax.set_title(f"m = {m}")
        ax.set_xlabel("Training round")
        ax.grid(True, linestyle=":", alpha=0.5)

    first = configs[0]
    episodes = first["eval_bins"] * first["eval_episodes_per_bin"]
    axes[0].set_ylabel(f"Mean fill ratio ({episodes} episodes)")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].legend(loc="lower right")
    fig.suptitle(f"3D online bin packing, k = {first['lookahead']}")
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"curves.{suffix}", dpi=200, bbox_inches="tight")

    metadata = {
        "date": date.today().isoformat(),
        "script": "scripts/binpack3d/experiments/compare.py",
        "what": (
            "Learned curve: eval/fill logged during training (greedy policy, "
            "evaluated every eval_every rounds). Random line: random_actions "
            "with the same selection window on the same evaluation set."
        ),
        "problem": {
            "bin_size": first["bin_size"],
            "item_sides": [first["min_size"], first["max_size"]],
            "lookahead": first["lookahead"],
        },
        "evaluation_set": {"seed": first["eval_seed"], "episodes": episodes},
        "random_seed": RANDOM_SEED,
        "runs": results,
    }
    (OUT_DIR / "curves.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {OUT_DIR}/curves.png, .pdf and .json")


if __name__ == "__main__":
    main()
