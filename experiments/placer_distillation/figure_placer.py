"""Plot the placer's offline KL and online fill from the saved 2 m pallet run.

Run with ``uv run python experiments/placer_distillation/figure_placer.py``.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUN = Path("runs/binpack3d/placer/pallet-2m-k10-m1")
TEACHER_RUN = Path("runs/binpack3d/pallet-2m-k10/m1")
OUTPUT = Path("figures/binpack3d/pallet-2m-k10/placer_distillation.pdf")


def main() -> None:
    events = EventAccumulator(str(RUN), size_guidance={"scalars": 0}).Reload()
    teacher_events = EventAccumulator(
        str(TEACHER_RUN), size_guidance={"scalars": 0}
    ).Reload()
    teacher_fill = float(teacher_events.Scalars("eval/fill")[-1].value)

    fig, (kl, fill) = plt.subplots(1, 2, figsize=(8.6, 2.9), layout="constrained")
    for tag, label, color in (
        ("train/kl", "Training", "#1f77b4"),
        ("val/kl", "Validation", "#d95f02"),
    ):
        curve = events.Scalars(tag)
        kl.plot(
            [int(point.step) for point in curve],
            [float(point.value) for point in curve],
            label=label,
            color=color,
            linewidth=1.7,
        )
    kl.set_yscale("log")
    kl.set_title("(a) Placement distillation (log KL)", loc="left")
    kl.set_ylabel("Mean KL divergence")
    kl.legend(frameon=False, loc="upper right")

    eval_curve = events.Scalars("eval/fill")
    epochs = [int(point.step) for point in eval_curve]
    fills = [float(point.value) for point in eval_curve]
    fill.plot(epochs, fills, "o-", color="#1f77b4", linewidth=1.7, markersize=4)
    fill.axhline(teacher_fill, color="#2a7947", linestyle="--", linewidth=1.5)
    fill.text(
        epochs[-1],
        teacher_fill + 0.0025,
        rf"Greedy teacher ($m=1$)  {teacher_fill:.4f}",
        color="#22613a",
        ha="right",
        va="bottom",
    )
    fill.text(
        epochs[-1],
        fills[-1] - 0.004,
        f"Final: {fills[-1]:.4f}",
        color="#175a8a",
        ha="right",
        va="top",
    )
    fill.set_title("(b) Single-pass placer at $m=1$", loc="left")
    fill.set_ylabel("Mean fill ratio")
    fill.set_ylim(0.575, 0.660)

    for ax in (kl, fill):
        ax.set_xlabel("Training epoch")
        ax.set_xticks(range(0, epochs[-1] + 1, 5))
        ax.set_xlim(-0.5, epochs[-1] + 0.5)
        ax.grid(linestyle=":", alpha=0.5)
        ax.spines[["top", "right"]].set_visible(False)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    plt.close(fig)
    print(f"teacher={teacher_fill:.4f}, final={fills[-1]:.4f}")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
