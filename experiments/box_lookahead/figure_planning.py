"""Plot planning learning curves and fill-vs-time trade-offs on the 2 m pallet.

Run with ``uv run python experiments/box_lookahead/figure_planning.py``. Reads:

- ``runs/binpack3d/pallet-2m-k10/{m1,m10}`` TensorBoard ``eval/fill`` scalars
- ``runs/binpack3d/placer/pallet-2m-k10-m1/train.log`` final online fill
- ``runs/binpack3d/rollout-pallet-2m-k6-m1/*/result.json`` (CE rollout ``H = 0..4``)
- ``runs/binpack3d/lookahead-pallet-2m-k10-m10/l{1,2,3}/result.json`` (CE lookahead ``l = 1..3``)

Writes ``learning_curves.pdf`` and ``fill_vs_time.pdf`` to
``figures/binpack3d/pallet-2m-k10/``.
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

OUT_DIR = Path("figures/binpack3d/pallet-2m-k10")

M1_RUN_DIR = Path("runs/binpack3d/pallet-2m-k10/m1")
M10_RUN_DIR = Path("runs/binpack3d/pallet-2m-k10/m10")
PLACER_LOG = Path("runs/binpack3d/placer/pallet-2m-k10-m1/train.log")
ROLLOUT_DIR = Path("runs/binpack3d/rollout-pallet-2m-k6-m1")
LOOKAHEAD_DIR = Path("runs/binpack3d/lookahead-pallet-2m-k10-m10")

ROLLOUT_POINTS: list[tuple[str, str, tuple[int, int], str]] = [
    ("d0", "$H=0$", (6, -11), "left"),
    ("d1-ce", "$H=1$", (6, -11), "left"),
    ("d2-ce", "$H=2$", (-7, 7), "right"),
    ("d3-ce", "$H=3$", (7, -11), "left"),
    ("d4-ce", "$H=4$", (7, 7), "left"),
]

LOOKAHEAD_POINTS: list[tuple[str, str, tuple[int, int], str]] = [
    ("l1", r"$\ell=1$", (6, -11), "left"),
    ("l2", r"$\ell=2$", (0, 8), "center"),
    ("l3", r"$\ell=3$", (-7, 7), "right"),
]


def load_eval_curve(run_dir: Path) -> tuple[list[int], list[float]]:
    """Read the ``eval/fill`` scalars logged during training in ``run_dir``."""
    accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    events = accumulator.Scalars("eval/fill")
    return [int(event.step) for event in events], [
        float(event.value) for event in events
    ]


def load_placer_final_fill(log_path: Path) -> float:
    """Parse the final epoch ``eval_fill`` from a placer training log."""
    matches = re.findall(
        r"^epoch \d+/\d+:.*eval_fill=([0-9.]+)", log_path.read_text(), re.MULTILINE
    )
    if not matches:
        raise ValueError(f"no eval_fill entry found in {log_path}")
    return float(matches[-1])


def load_result_metrics(run_dir: Path) -> tuple[float, float]:
    """Read ``(mean_fill, elapsed_s)`` from ``run_dir / 'result.json'``."""
    data = json.loads((run_dir / "result.json").read_text())
    return float(data["mean_fill"]), float(data["elapsed_s"])


def plot_learning_curves(
    m1_curve: tuple[list[int], list[float]],
    m10_curve: tuple[list[int], list[float]],
    placer_fill: float,
    l2_fill: float,
    l3_fill: float,
    out_path: Path,
) -> None:
    """Plot 2 m ``k = 10`` learning curves with placer and lookahead reference lines."""
    m1_rounds, m1_fills = m1_curve
    m10_rounds, m10_fills = m10_curve

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(
        m10_rounds,
        m10_fills,
        color="#1f77b4",
        linewidth=1.8,
        label=rf"$m = 10$, $\hat\mu_0$ (final {m10_fills[-1]:.4f}, peak {max(m10_fills):.4f})",
    )
    ax.plot(
        m1_rounds,
        m1_fills,
        color="#ff7f0e",
        linewidth=1.8,
        label=rf"$m = 1$, greedy $V_\theta$ (final {m1_fills[-1]:.4f})",
    )
    ax.axhline(
        placer_fill,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.4,
        label=rf"Distilled placer $\mu_\phi^2$, $m = 1$ ({placer_fill:.4f})",
    )
    ax.axhline(
        l2_fill,
        color="#9467bd",
        linestyle="-.",
        linewidth=1.4,
        label=rf"CE box lookahead $\ell = 2$, $m = 10$ ({l2_fill:.4f})",
    )
    ax.axhline(
        l3_fill,
        color="#d62728",
        linestyle=":",
        linewidth=1.7,
        label=rf"CE box lookahead $\ell = 3$, $m = 10$ ({l3_fill:.4f})",
    )

    ax.set_title(r"2 m pallet ($k = 10$): training curves and planning references")
    ax.set_xlabel("Training round")
    ax.set_ylabel("Mean fill ratio (256 episodes)")
    ax.set_xlim(0, max(m10_rounds))
    ax.set_ylim(0.26, 0.79)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_fill_vs_time(
    rollout_pts: list[tuple[str, float, float, tuple[int, int], str]],
    lookahead_pts: list[tuple[str, float, float, tuple[int, int], str]],
    out_path: Path,
) -> None:
    """Plot mean fill vs. log wall-clock time for rollout and box lookahead."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))

    ax.plot(
        [t for _, _, t, _, _ in lookahead_pts],
        [f for _, f, _, _, _ in lookahead_pts],
        marker="o",
        markersize=5.5,
        linewidth=1.8,
        color="#1f77b4",
        label=r"2 m, $k=10, m=10$: CE box lookahead + placer ($\ell=1$–$3$)",
    )
    ax.plot(
        [t for _, _, t, _, _ in rollout_pts],
        [f for _, f, _, _, _ in rollout_pts],
        marker="s",
        markersize=5.2,
        linewidth=1.8,
        color="#ff7f0e",
        label=r"2 m, $k=6, m=1$: greedy rollout ($H=0$–$4$)",
    )

    for label, fill, elapsed_s, offset, ha in lookahead_pts:
        ax.annotate(
            label,
            xy=(elapsed_s, fill),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            fontsize=9,
            color="#1f77b4",
        )
    for label, fill, elapsed_s, offset, ha in rollout_pts:
        ax.annotate(
            label,
            xy=(elapsed_s, fill),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            fontsize=9,
            color="#d95f02",
        )

    ax.set_xscale("log")
    ax.set_xticks([30, 100, 300, 1000, 3000])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(20, 6500)
    ax.set_ylim(0.618, 0.768)
    ax.set_title("2 m pallet: mean fill vs. evaluation time (256 episodes)")
    ax.set_xlabel("Wall-clock time (s, log scale, one GPU)")
    ax.set_ylabel("Mean fill ratio (256 episodes)")
    ax.grid(True, which="major", linestyle=":", alpha=0.55)
    ax.grid(True, which="minor", linestyle=":", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    m1_curve = load_eval_curve(M1_RUN_DIR)
    m10_curve = load_eval_curve(M10_RUN_DIR)
    placer_fill = load_placer_final_fill(PLACER_LOG)

    rollout_pts = [
        (label, *load_result_metrics(ROLLOUT_DIR / subdir), offset, ha)
        for subdir, label, offset, ha in ROLLOUT_POINTS
    ]
    lookahead_pts = [
        (label, *load_result_metrics(LOOKAHEAD_DIR / subdir), offset, ha)
        for subdir, label, offset, ha in LOOKAHEAD_POINTS
    ]

    l2_fill = lookahead_pts[1][1]
    l3_fill = lookahead_pts[2][1]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    learning_path = OUT_DIR / "learning_curves.pdf"
    fill_time_path = OUT_DIR / "fill_vs_time.pdf"

    plot_learning_curves(
        m1_curve, m10_curve, placer_fill, l2_fill, l3_fill, learning_path
    )
    plot_fill_vs_time(rollout_pts, lookahead_pts, fill_time_path)

    print(
        f"m1 final={m1_curve[1][-1]:.4f}, m10 final={m10_curve[1][-1]:.4f} "
        f"(peak={max(m10_curve[1]):.4f}), placer={placer_fill:.4f}, "
        f"l2={l2_fill:.4f}, l3={l3_fill:.4f}"
    )
    print(f"Saved {learning_path} and {fill_time_path}")


if __name__ == "__main__":
    main()
