"""Evaluate Monte Carlo truncated rollout on a trained 3D value network (m = 1).

Run with ``uv run python scripts/binpack3d/eval_rollout.py --horizon 2 --samples 1``.
Reads model architecture, problem dimensions and evaluation set settings from
``<run-dir>/config.json``.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from jaxtyping import Int64
from torch import Tensor

from binpack3d.env.candidates import snap_to_lattice
from binpack3d.env.environment import Observation
from binpack3d.env.generators import UniformGenerator
from binpack3d.evaluation import EvaluationSet, evaluate
from binpack3d.policy_iteration.acting import greedy_actions, one_step_scores
from binpack3d.policy_iteration.rollout import rollout_scores
from binpack3d.policy_iteration.value import ValueNetwork

DEFAULT_RUN_DIR = Path("runs/binpack3d/m-ablation-k6/m1")
ROLLOUT_CHUNK = 256


def main(
    run_dir: Path,
    checkpoint: str,
    horizon: int,
    samples: int,
    top_k: int | None,
    rollout_seed: int,
    episodes_per_bin: int | None,
) -> None:
    """Load a trained m = 1 value network and evaluate rollout on its eval set."""
    config = json.loads((run_dir / "config.json").read_text())
    selection_window = int(config["selection_window"])
    if selection_window != 1:
        raise ValueError(
            f"eval_rollout.py currently supports selection_window == 1, "
            f"got {selection_window} in {run_dir / 'config.json'}"
        )

    lookahead = int(config["lookahead"])
    raw_bin_size = config["bin_size"]
    bin_size = (
        float(raw_bin_size[0]),
        float(raw_bin_size[1]),
        float(raw_bin_size[2]),
    )
    tolerance = float(config.get("tolerance", 1e-4))
    score_chunk = int(config["score_chunk"])
    num_episodes_per_bin = (
        int(config["eval_episodes_per_bin"])
        if episodes_per_bin is None
        else episodes_per_bin
    )
    if num_episodes_per_bin < 1:
        raise ValueError(
            f"episodes_per_bin must be at least 1, got {num_episodes_per_bin}"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = UniformGenerator(float(config["min_size"]), float(config["max_size"]))
    eval_set = EvaluationSet(
        bin_size=bin_size,
        max_items=int(config["max_items"]),
        generator=generator,
        tolerance=tolerance,
        seed=int(config["eval_seed"]),
        num_bins=int(config["eval_bins"]),
        episodes_per_bin=num_episodes_per_bin,
    )

    network = ValueNetwork(
        lookahead=lookahead,
        selection_window=selection_window,
        width=int(config.get("width", 64)),
        num_layers=int(config.get("layers", 2)),
        num_heads=int(config.get("num_heads", 4)),
        feedforward_width=int(config.get("feedforward_width", 128)),
    ).to(device)
    network.load_state_dict(
        torch.load(run_dir / checkpoint, map_location=device, weights_only=True)
    )
    network.eval()

    eval_bin_size = snap_to_lattice(
        torch.tensor(eval_set.bin_size, dtype=torch.float32, device=device),
        eval_set.tolerance,
    )

    def base_policy(obs: Observation) -> Int64[Tensor, " B"]:
        scores = one_step_scores(
            network, obs, selection_window, eval_bin_size, score_chunk
        )
        return greedy_actions(scores)

    rng = torch.Generator().manual_seed(rollout_seed)

    def rollout_policy(obs: Observation) -> Int64[Tensor, " B"]:
        scores = rollout_scores(
            network=network,
            base_policy=base_policy,
            obs=obs,
            selection_window=selection_window,
            bin_size=eval_bin_size,
            tolerance=eval_set.tolerance,
            item_generator=generator,
            horizon=horizon,
            num_samples=samples,
            rng=rng,
            score_chunk=score_chunk,
            rollout_chunk=ROLLOUT_CHUNK,
            top_k=top_k,
        )
        return greedy_actions(scores)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    result = evaluate(eval_set, rollout_policy, lookahead, selection_window, device)
    elapsed = time.perf_counter() - start

    top_k_label = "all" if top_k is None else str(top_k)
    full_list_count = int(result.full_list.sum().item())
    print(f"device: {device}")
    print(f"run: {run_dir / checkpoint}")
    print(
        f"horizon: {horizon}, samples: {samples}, top_k: {top_k_label}, "
        f"episodes: {eval_set.num_episodes}"
    )
    print(f"mean fill: {result.fill.mean().item():.4f}")
    print(f"full list: {full_list_count}/{eval_set.num_episodes}")
    print(f"elapsed: {elapsed:.1f} s")
    if device == "cuda":
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"peak GPU memory allocated: {peak:.2f} GiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--checkpoint", default="network.pt")
    parser.add_argument("--horizon", type=int, default=2)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--rollout-seed", type=int, default=0)
    parser.add_argument("--episodes-per-bin", type=int, default=None)
    args = parser.parse_args()
    main(
        run_dir=args.run_dir,
        checkpoint=args.checkpoint,
        horizon=args.horizon,
        samples=args.samples,
        top_k=args.top_k,
        rollout_seed=args.rollout_seed,
        episodes_per_bin=args.episodes_per_bin,
    )
