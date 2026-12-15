"""Plot box-order rollout and the paired comparisons at fixed total horizon.

Run with ``uv run python experiments/box_lookahead/figure_neural_rollout.py``.
"""

import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path("runs/binpack3d")
SEARCH = ROOT / "lookahead-pallet-2m-k10-m10"
ROLLOUT = ROOT / "neural-rollout-pallet-2m-k10-m10"
OUTPUT = Path("figures/binpack3d/pallet-2m-k10/box_order_rollout.pdf")


def fills(depth: int, horizon: int) -> list[float]:
    """Keep the original episode order for differences within each pair."""
    run = ROLLOUT / f"l{depth}-h{horizon}" if horizon else SEARCH / f"l{depth}"
    result = json.loads((run / "result.json").read_text())
    if (
        result["eval_seed"] != 1_000_000
        or result["eval_bins"] != 32
        or result["eval_episodes_per_bin"] != 8
        or len(result["fills"]) != 256
        or result["full_list_count"]
    ):
        raise ValueError(f"Unexpected evaluation set or capacity termination in {run}")
    return result["fills"]


def main() -> None:
    fig, (curve, paired) = plt.subplots(1, 2, figsize=(8.6, 2.85), layout="constrained")
    horizons = range(10)
    means = [mean(fills(1, h)) for h in horizons]
    curve.plot(horizons, means, "o-", color="#1f77b4", linewidth=1.7, markersize=4)
    curve.set_title(r"(a) Longer rollout at $\ell=1$", loc="left")
    curve.set_xlabel(r"Rollout steps $H$")
    curve.set_ylabel("Mean fill ratio")
    curve.set_xticks(horizons)
    curve.set_ylim(0.715, 0.761)
    best = max(horizons, key=means.__getitem__)
    curve.annotate(
        f"{means[best]:.4f}",
        (best, means[best]),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        color="#175a8a",
    )

    splits = [(1, 1), (1, 2), (2, 1)]
    paired.axvline(0, color="0.35", linewidth=1)
    for row, (depth, horizon) in enumerate(splits):
        policy = fills(depth, horizon)
        search = fills(depth + horizon, 0)
        delta = [x - y for x, y in zip(policy, search, strict=True)]
        paired.errorbar(
            mean(delta),
            row,
            xerr=1.96 * stdev(delta) / sqrt(len(delta)),
            fmt="o",
            capsize=4,
            color="#1f77b4",
        )
    paired.set_title(r"(b) Replacing search at fixed $T$", loc="left")
    paired.set_xlabel(r"Mean fill difference from $(T,0)$")
    paired.set_yticks(
        range(len(splits)),
        [rf"$T={depth + h}$   $({depth},{h})$" for depth, h in splits],
    )
    paired.set_ylim(2.5, -0.5)
    paired.set_xticks([-0.008, -0.004, 0, 0.004])
    paired.axhline(0.5, linestyle="--", color="0.8", linewidth=0.8)
    for ax in (curve, paired):
        ax.grid(linestyle=":", alpha=0.5, axis="y" if ax is curve else "x")
        ax.spines[["top", "right"]].set_visible(False)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    plt.close(fig)


if __name__ == "__main__":
    main()
