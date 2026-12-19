"""Compare each planner with the base policy on the same arrival sequences."""

import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

ROOT = Path("runs/binpack3d")
EXPERIMENT = ROOT / "distribution-shift-pallet-2m-k10-m10"
BETAS = ("0.00", "0.50", "1.00", "1.50", "1.75")
PLANNERS = {"l1-h0": (1, 0), "l3-h0": (3, 0), "l1-h7": (1, 7)}
POLICIES = ("standalone", *PLANNERS)
REFERENCES = {
    "l3-h0": ROOT / "lookahead-pallet-2m-k10-m10/l3/result.json",
    "l1-h7": ROOT / "neural-rollout-pallet-2m-k10-m10/l1-h7/result.json",
}


@dataclass(frozen=True)
class EvalResult:
    path: Path
    fills: list[float]
    full_list_count: int
    reused: bool


def load_result(beta: str, policy: str) -> EvalResult | None:
    """Check that the policy, checkpoints and episode order match this study."""
    path = EXPERIMENT / f"beta-{beta}" / policy / "result.json"
    reused = beta == "1.00" and policy in REFERENCES and not path.is_file()
    if reused:
        path = REFERENCES[policy]
    if not path.is_file():
        return None

    data = json.loads(path.read_text())
    if reused:
        # The original search runs predate the shape and rollout flags.
        data.setdefault("aspect_beta", 1.0)
        data.setdefault("policy", "lookahead")
        data.setdefault("rollout_horizon", 0)

    standalone = policy == "standalone"
    depth, horizon = (None, None) if standalone else PLANNERS[policy]
    selector = ROOT / "selector/pallet-2m-k10-m10/network.pt"
    expected = {
        "policy": "standalone" if standalone else "lookahead",
        "depth": depth,
        "rollout_horizon": horizon,
        "aspect_beta": float(beta),
        "lookahead": 10,
        "selection_window": 10,
        "run_dir": str(ROOT / "pallet-2m-k10/m10"),
        "placer": str(ROOT / "placer/pallet-2m-k10-m1/network.pt"),
        "selector": str(selector) if standalone or horizon else None,
        "mean_item": None if standalone else [0.25] * 3,
        "eval_seed": 1_000_000,
        "eval_bins": 32,
        "eval_episodes_per_bin": 8,
    }
    if not standalone:
        expected["checkpoint"] = "network.pt"
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"{path}: expected {key}={value}, got {data.get(key)}")

    fills = data["fills"]
    if len(fills) != 256 or not all(0 <= fill <= 1 for fill in fills):
        raise ValueError(f"{path}: expected 256 fill ratios between 0 and 1")
    return EvalResult(path, fills, data["full_list_count"], reused)


def gain(planner: EvalResult | None, base: EvalResult | None) -> str:
    """Mean paired fill difference in percentage points."""
    if planner is None or base is None:
        return "--"
    pairs = zip(planner.fills, base.fills, strict=True)
    return f"{100 * mean(p - b for p, b in pairs):+.2f}"


def main() -> None:
    print("Mean fill (%) and gains over standalone (percentage points)")
    headers = (*POLICIES, *(f"{name} gain" for name in PLANNERS), "full_list")
    print("beta", *(f"{name:>11}" for name in headers))
    for beta in BETAS:
        results = [load_result(beta, policy) for policy in POLICIES]
        present = [r for r in results if r is not None]
        fills = [
            f"{mean(r.fills):.2%}{'*' if r.reused else ''}" if r else "--"
            for r in results
        ]
        gains = [gain(planner, results[0]) for planner in results[1:]]
        count = sum(r.full_list_count for r in present) if present else "--"
        print(beta, *(f"{cell:>11}" for cell in (*fills, *gains, count)))
        for result in present:
            if result.full_list_count:
                print(
                    f"  {result.path}: {result.full_list_count} capacity terminations"
                )
    print("* Reused box-order result.  -- Missing result.")


if __name__ == "__main__":
    main()
