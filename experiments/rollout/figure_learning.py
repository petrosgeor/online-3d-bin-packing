"""Compare fixed-order value learning with four-step rollout at two bin heights."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

OUT_PATH = Path("figures/binpack3d/rollout-k6-m1/learning_curves.pdf")

BIN_1M_RUN = Path("runs/binpack3d/m-ablation-k6/m1")
PALLET_2M_RUN = Path("runs/binpack3d/pallet-2m-k6/m1")
BIN_1M_H4 = Path("runs/binpack3d/rollout-ablation-k6-m1/d4-ce/result.json")
PALLET_2M_H4 = Path("runs/binpack3d/rollout-pallet-2m-k6-m1/d4-ce/result.json")


def load_eval_curve(run_dir: Path) -> tuple[list[int], list[float]]:
    """Read the ``eval/fill`` scalars logged during training in ``run_dir``."""
    accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    events = accumulator.Scalars("eval/fill")
    return [int(event.step) for event in events], [
        float(event.value) for event in events
    ]


def load_mean_fill(result_path: Path) -> float:
    """Read ``mean_fill`` from a saved evaluation ``result.json``."""
    return float(json.loads(result_path.read_text())["mean_fill"])


def main() -> None:
    rounds_1m, fills_1m = load_eval_curve(BIN_1M_RUN)
    rounds_2m, fills_2m = load_eval_curve(PALLET_2M_RUN)
    h4_1m = load_mean_fill(BIN_1M_H4)
    h4_2m = load_mean_fill(PALLET_2M_H4)

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(
        rounds_2m,
        fills_2m,
        color="#1f77b4",
        linewidth=1.8,
        label=rf"2 m pallet, greedy $V_\theta$ (iteration 400: {fills_2m[-1]:.3f})",
    )
    ax.plot(
        rounds_1m,
        fills_1m,
        color="#ff7f0e",
        linewidth=1.8,
        label=rf"1 m bin, greedy $V_\theta$ (iteration 400: {fills_1m[-1]:.3f})",
    )
    ax.axhline(
        h4_2m,
        color="#1f77b4",
        linestyle="--",
        linewidth=1.3,
        alpha=0.85,
        label=rf"2 m pallet, CE rollout $H = 4$ ({h4_2m:.3f})",
    )
    ax.axhline(
        h4_1m,
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.3,
        alpha=0.85,
        label=rf"1 m bin, CE rollout $H = 4$ ({h4_1m:.3f})",
    )

    ax.set_title(r"Fixed box order ($k = 6, m = 1$): base value-network training")
    ax.set_xlabel("API iteration")
    ax.set_ylabel("Mean fill ratio (256 episodes)")
    ax.set_xlim(0, max(rounds_1m[-1], rounds_2m[-1]))
    ax.set_ylim(0.24, 0.72)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.tight_layout()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(
        f"1m: round 400={fills_1m[-1]:.4f}, H=4={h4_1m:.4f}; "
        f"2m: round 400={fills_2m[-1]:.4f}, H=4={h4_2m:.4f}"
    )
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
