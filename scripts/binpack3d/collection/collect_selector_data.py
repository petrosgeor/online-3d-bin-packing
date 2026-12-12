"""Collect one-step item scores for selector distillation.

The value run supplies the packing problem and the frozen placer checkpoint.
Each split follows the placer's proposals with epsilon-greedy item selection.
Writes train.pt, val.pt and config.json under runs/binpack3d/selector-data/.
"""

import argparse
import json
import subprocess
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from binpack3d.distillation.selector_dataset import (
    SelectorDataset,
    collect_selector_dataset,
)
from binpack3d.env.environment import BinPackingEnv
from binpack3d.env.generators import UniformGenerator
from binpack3d.policies.placer import load_placer
from binpack3d.policy_iteration.value import ValueNetwork

DATA_ROOT = Path("runs/binpack3d/selector-data")
DEFAULT_RUN_DIR = Path("runs/binpack3d/pallet-2m-k10/m10")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--out-name", required=True, help="New dataset directory name")
    parser.add_argument(
        "--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="Value run"
    )
    parser.add_argument(
        "--checkpoint", default="network.pt", help="Value weights in the run"
    )
    parser.add_argument(
        "--placer", type=Path, help="Override the run's placer checkpoint"
    )
    parser.add_argument(
        "--epsilon", type=float, default=0.1, help="Item exploration probability"
    )
    parser.add_argument("--bins", type=int, default=64, help="Parallel environments")
    parser.add_argument(
        "--train-steps-per-bin", type=int, default=6250, help="Train steps per bin"
    )
    parser.add_argument(
        "--val-steps-per-bin", type=int, default=313, help="Validation steps per bin"
    )
    parser.add_argument(
        "--train-seed", type=int, default=10_000, help="Training split seed"
    )
    parser.add_argument(
        "--val-seed", type=int, default=20_000, help="Validation split seed"
    )
    return parser.parse_args()


def load_value(config: dict[str, Any], checkpoint: Path, device: str) -> ValueNetwork:
    """Rebuild the frozen value teacher from its training configuration."""
    network = ValueNetwork(
        lookahead=config["lookahead"],
        selection_window=config["selection_window"],
        width=config.get("width", 64),
        num_layers=config.get("layers", 2),
        num_heads=config.get("num_heads", 4),
        feedforward_width=config.get("feedforward_width", 128),
    ).to(device)
    weights = torch.load(checkpoint, map_location=device, weights_only=True)
    network.load_state_dict(weights)
    network.eval()
    network.requires_grad_(False)
    return network


def main() -> None:
    args = parse_args()
    name = Path(args.out_name)
    if not name.parts or name.is_absolute() or ".." in name.parts:
        raise ValueError(
            "--out-name must name a dataset under the selector data directory"
        )
    out_dir = DATA_ROOT / name
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists")

    config = json.loads((args.run_dir / "config.json").read_text())
    if len({args.train_seed, args.val_seed, config["eval_seed"]}) != 3:
        raise ValueError("training, validation and evaluation seeds must be distinct")
    if min(args.train_steps_per_bin, args.val_steps_per_bin) < 1:
        raise ValueError("both splits need at least one step per bin")

    # Load both teachers once. The value run determines k, m and the geometry.
    placer_path = args.placer or config.get("placer_checkpoint")
    if not placer_path:
        raise ValueError("the value run has no placer checkpoint, pass --placer")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bin_size = tuple(config["bin_size"])
    network = load_value(config, args.run_dir / args.checkpoint, device)
    placer = load_placer(Path(placer_path), network.lookahead, bin_size, device)

    # Keep the environment settings used for both splits with the dataset.
    problem: dict[str, Any] = {
        "bin_size": bin_size,
        "max_items": config["max_items"],
        "lookahead": network.lookahead,
        "selection_window": network.selection_window,
        "tolerance": config.get("tolerance", 1e-4),
    }

    def collect_split(seed: int, steps: int) -> tuple[SelectorDataset, dict[str, Any]]:
        """Start a fresh item stream and exploration generator for each split."""
        env = BinPackingEnv(
            batch_size=args.bins,
            **problem,
            generator=UniformGenerator(config["min_size"], config["max_size"]),
            seed=seed,
            device=device,
        )
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        dataset, stats = collect_selector_dataset(
            network=network,
            placer=placer,
            env=env,
            steps_per_bin=steps,
            epsilon=args.epsilon,
            score_chunk=config["score_chunk"],
            rng=torch.Generator().manual_seed(seed),
        )
        peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None
        summary = {
            "num_states": dataset.num_states,
            **asdict(stats),
            "elapsed_s": time.perf_counter() - start,
            "peak_gpu_gib": peak,
        }
        print(f"seed {seed}: {json.dumps(summary)}", flush=True)
        return dataset, summary

    started = datetime.now().isoformat(timespec="seconds")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    train_data, train_summary = collect_split(args.train_seed, args.train_steps_per_bin)
    val_data, val_summary = collect_split(args.val_seed, args.val_steps_per_bin)

    out_dir.mkdir(parents=True)
    train_data.save(out_dir / "train.pt")
    val_data.save(out_dir / "val.pt")
    record = {
        "package": "binpack3d",
        "kind": "selector",
        "out_name": args.out_name,
        "started": started,
        "git_commit": commit,
        "uncommitted_changes": bool(changes),
        "device": device,
        "run_dir": str(args.run_dir),
        "checkpoint": args.checkpoint,
        "placer_checkpoint": str(placer_path),
        **problem,
        "min_size": config["min_size"],
        "max_size": config["max_size"],
        "score_chunk": config["score_chunk"],
        "bins": args.bins,
        "epsilon": args.epsilon,
        "train_seed": args.train_seed,
        "val_seed": args.val_seed,
        "eval_seed": config["eval_seed"],
        "train_steps_per_bin": args.train_steps_per_bin,
        "val_steps_per_bin": args.val_steps_per_bin,
        "train": train_summary,
        "val": val_summary,
    }
    (out_dir / "config.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
