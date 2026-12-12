"""Evaluate Monte Carlo truncated rollout on a trained 3D value network (m = 1).

Run with ``uv run python scripts/binpack3d/evaluation/eval_rollout.py --depth 1 --samples 1``.
Reads model architecture, problem dimensions and evaluation set settings from
``<run-dir>/config.json``. Depth 0 is the one-step greedy policy. With
``--certainty-equivalent``, every imagined arrival is the mean item, with sides
``(min_size + max_size) / 2``; the real item sequences stay uniform. With
``--out-dir``, the settings and the fill of every episode go to
``<out-dir>/result.json`` once the evaluation has finished.
"""

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
from jaxtyping import Int64
from torch import Tensor

from binpack3d.env.candidates import snap_to_lattice
from binpack3d.env.environment import Observation
from binpack3d.env.generators import (
    ConstantGenerator,
    ItemGenerator,
    UniformGenerator,
)
from binpack3d.evaluation import EvaluationSet, evaluate
from binpack3d.planning.rollout import rollout_scores
from binpack3d.policy_iteration.acting import greedy_actions, one_step_scores
from binpack3d.policy_iteration.value import ValueNetwork

DEFAULT_RUN_DIR = Path("runs/binpack3d/m-ablation-k6/m1")
ROLLOUT_CHUNK = 256


def git_commit() -> tuple[str, bool]:
    """Return the current commit hash and whether tracked files have changes."""
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    changes = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return commit, changes != ""


def main(
    run_dir: Path,
    checkpoint: str,
    depth: int,
    samples: int,
    certainty_equivalent: bool,
    top_k: int | None,
    rollout_seed: int,
    episodes_per_bin: int | None,
    out_dir: Path | None,
) -> None:
    """Load a trained m = 1 value network and evaluate rollout on its eval set."""
    if out_dir is not None and out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists")
    if certainty_equivalent and samples != 1:
        raise ValueError(
            f"certainty equivalence is deterministic: use --samples 1, got {samples}"
        )
    started = datetime.now().isoformat(timespec="seconds")
    commit, uncommitted_changes = git_commit()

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
    min_size = float(config["min_size"])
    max_size = float(config["max_size"])
    generator = UniformGenerator(min_size, max_size)
    # Imagined arrivals: the mean item (certainty equivalence) or the real
    # distribution (Monte Carlo).
    rollout_generator: ItemGenerator = generator
    if certainty_equivalent:
        mean_side = (min_size + max_size) / 2
        rollout_generator = ConstantGenerator((mean_side, mean_side, mean_side))
    arrivals = "none" if depth == 0 else "ce" if certainty_equivalent else "mc"
    samples_used = 0 if depth == 0 else samples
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
            item_generator=rollout_generator,
            depth=depth,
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
    mean_fill = result.fill.mean().item()
    full_list_count = int(result.full_list.sum().item())
    peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None
    print(f"device: {device}")
    print(f"run: {run_dir / checkpoint}")
    print(
        f"depth: {depth}, arrivals: {arrivals}, samples: {samples_used}, "
        f"top_k: {top_k_label}, episodes: {eval_set.num_episodes}"
    )
    print(f"mean fill: {mean_fill:.4f}")
    print(f"full list: {full_list_count}/{eval_set.num_episodes}")
    print(f"elapsed: {elapsed:.1f} s")
    if peak is not None:
        print(f"peak GPU memory allocated: {peak:.2f} GiB")

    if out_dir is not None:
        out_dir.mkdir(parents=True)
        record = {
            "started": started,
            "git_commit": commit,
            "uncommitted_changes": uncommitted_changes,
            "device": device,
            "run_dir": str(run_dir),
            "checkpoint": checkpoint,
            "depth": depth,
            "arrivals": arrivals,
            "samples": samples_used,
            "top_k": top_k,
            "rollout_seed": rollout_seed,
            "rollout_chunk": ROLLOUT_CHUNK,
            "eval_seed": eval_set.seed,
            "eval_bins": eval_set.num_bins,
            "eval_episodes_per_bin": eval_set.episodes_per_bin,
            "num_episodes": eval_set.num_episodes,
            "mean_fill": mean_fill,
            "full_list_count": full_list_count,
            "elapsed_s": elapsed,
            "peak_gpu_gib": peak,
            # Entry j * eval_bins + b is bin b's episode j, the same sequence
            # in every run, so runs can be compared episode by episode.
            "fills": result.fill.tolist(),
        }
        (out_dir / "result.json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"wrote {out_dir / 'result.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--checkpoint", default="network.pt")
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--certainty-equivalent", action="store_true")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--rollout-seed", type=int, default=0)
    parser.add_argument("--episodes-per-bin", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    main(
        run_dir=args.run_dir,
        checkpoint=args.checkpoint,
        depth=args.depth,
        samples=args.samples,
        certainty_equivalent=args.certainty_equivalent,
        top_k=args.top_k,
        rollout_seed=args.rollout_seed,
        episodes_per_bin=args.episodes_per_bin,
        out_dir=args.out_dir,
    )
