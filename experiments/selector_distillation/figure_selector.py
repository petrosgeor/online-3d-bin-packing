"""Plot the selector's offline KL and online fill from the saved 2 m pallet run.

Run with ``uv run python experiments/selector_distillation/figure_selector.py``.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUN = Path("runs/binpack3d/selector/pallet-2m-k10-m10")
TEACHER = Path("runs/binpack3d/lookahead-pallet-2m-k10-m10/l1/result.json")
OUTPUT = Path("figures/binpack3d/pallet-2m-k10/selector_distillation.pdf")


def main() -> None:
    events = EventAccumulator(str(RUN)).Reload()
    evaluations = json.loads((RUN / "evaluation.json").read_text())
    teacher = json.loads(TEACHER.read_text())["mean_fill"]

    fig, (kl, fill) = plt.subplots(1, 2, figsize=(8.6, 2.9), layout="constrained")
    for tag, label, color in (
        ("train/kl", "Training", "#1f77b4"),
        ("val/kl", "Validation", "#d95f02"),
    ):
        curve = events.Scalars(tag)
        kl.plot(
            [point.step for point in curve],
            [point.value for point in curve],
            label=label,
            color=color,
            linewidth=1.7,
        )
    kl.set_title("(a) Item selection", loc="left")
    kl.set_ylabel("Mean KL divergence")
    kl.legend(frameon=False)

    epochs = sorted(map(int, evaluations))
    fills = [evaluations[str(epoch)]["mean_fill"] for epoch in epochs]
    fill.plot(epochs, fills, "o-", color="#1f77b4", linewidth=1.7, markersize=4)
    fill.axhline(teacher, color="#2a7947", linestyle="--", linewidth=1.5)
    fill.text(
        1,
        teacher - 0.003,
        rf"Teacher ($\ell=1$)  {teacher:.4f}",
        color="#22613a",
        va="top",
    )
    fill.text(
        epochs[-1], fills[-1] + 0.003, f"{fills[-1]:.4f}", color="#175a8a", ha="right"
    )
    fill.set_title("(b) Selector with frozen placer", loc="left")
    fill.set_ylabel("Mean fill ratio")
    fill.set_ylim(0.65, 0.725)

    for ax in (kl, fill):
        ax.set_xlabel("Training epoch")
        ax.set_xticks(range(0, epochs[-1] + 1, 5))
        ax.set_xlim(-0.5, epochs[-1] + 0.5)
        ax.grid(linestyle=":", alpha=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    plt.close(fig)


if __name__ == "__main__":
    main()
