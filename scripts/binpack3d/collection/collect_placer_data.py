"""Collect placement scores for distillation with a trained 3D value network.

Run with ``uv run python scripts/binpack3d/collection/collect_placer_data.py --out-name <name>``.
Reads the model and problem settings from ``<run-dir>/config.json``. Plays
``--bins`` bins epsilon-greedily and records, at every visited state, every
legal candidate and its one-step score ``r + V(x)``. The train and validation
splits use their own item seeds, both different from the run's evaluation
seed. Once both splits are collected, ``train.pt``, ``val.pt`` and
``config.json`` go to ``runs/binpack3d/policy-data/<out-name>/``.
"""

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from binpack3d.distillation.placer_dataset import (
    PlacerDataset,
    collect_placer_dataset,
)
from binpack3d.env.environment import BinPackingEnv
from binpack3d.env.generators import UniformGenerator
from binpack3d.policy_iteration.value import ValueNetwork

DATA_ROOT = Path("runs/binpack3d/policy-data")
DEFAULT_RUN_DIR = Path("runs/binpack3d/m-ablation-k6/m1")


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
    out_name: str,
    run_dir: Path,
    checkpoint: str,
    epsilon: float,
    bins: int,
    train_steps_per_bin: int,
    val_steps_per_bin: int,
    train_seed: int,
    val_seed: int,
) -> None:
    """Collect the train and validation splits and write them with their config."""
    out_dir = DATA_ROOT / out_name
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists")
    started = datetime.now().isoformat(timespec="seconds")
    commit, uncommitted_changes = git_commit()

    config = json.loads((run_dir / "config.json").read_text())
    eval_seed = int(config["eval_seed"])
    if eval_seed in (train_seed, val_seed):
        raise ValueError(
            f"train_seed ({train_seed}) and val_seed ({val_seed}) must differ "
            f"from the run's eval_seed ({eval_seed})"
        )
    if train_seed == val_seed:
        raise ValueError(f"train_seed and val_seed must differ, both are {train_seed}")

    lookahead = int(config["lookahead"])
    selection_window = int(config["selection_window"])
    raw_bin_size = config["bin_size"]
    bin_size = (
        float(raw_bin_size[0]),
        float(raw_bin_size[1]),
        float(raw_bin_size[2]),
    )
    min_size = float(config["min_size"])
    max_size = float(config["max_size"])
    max_items = int(config["max_items"])
    tolerance = float(config.get("tolerance", 1e-4))
    score_chunk = int(config["score_chunk"])
    width = int(config.get("width", 64))
    layers = int(config.get("layers", 2))
    num_heads = int(config.get("num_heads", 4))
    feedforward_width = int(config.get("feedforward_width", 128))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    network = ValueNetwork(
        lookahead=lookahead,
        selection_window=selection_window,
        width=width,
        num_layers=layers,
        num_heads=num_heads,
        feedforward_width=feedforward_width,
    ).to(device)
    network.load_state_dict(
        torch.load(run_dir / checkpoint, map_location=device, weights_only=True)
    )
    network.eval()

    def collect(seed: int, steps_per_bin: int) -> tuple[PlacerDataset, dict[str, Any]]:
        """Collect one split from item seed ``seed`` and summarize it."""
        env = BinPackingEnv(
            batch_size=bins,
            bin_size=bin_size,
            max_items=max_items,
            lookahead=lookahead,
            selection_window=selection_window,
            generator=UniformGenerator(min_size, max_size),
            tolerance=tolerance,
            seed=seed,
            device=device,
        )
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        dataset, stats = collect_placer_dataset(
            network,
            env,
            steps_per_bin,
            epsilon,
            score_chunk,
            torch.Generator().manual_seed(seed),
        )
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None
        total_valid = int(dataset.offsets[-1])
        summary = {
            "num_states": dataset.num_states,
            "total_valid_candidates": total_valid,
            "mean_valid_per_state": total_valid / dataset.num_states,
            "episodes_finished": stats.episodes_finished,
            "full_list_episodes": stats.full_list_episodes,
            "mean_finished_fill": stats.mean_finished_fill,
            "elapsed_s": elapsed,
            "peak_gpu_gib": peak,
        }
        print(f"seed {seed}: {json.dumps(summary)}")
        return dataset, summary

    train_data, train_summary = collect(train_seed, train_steps_per_bin)
    val_data, val_summary = collect(val_seed, val_steps_per_bin)

    out_dir.mkdir(parents=True)
    train_data.save(out_dir / "train.pt")
    val_data.save(out_dir / "val.pt")
    record = {
        "package": "binpack3d",
        "out_name": out_name,
        "started": started,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
        "device": device,
        "run_dir": str(run_dir),
        "checkpoint": checkpoint,
        "bin_size": bin_size,
        "min_size": min_size,
        "max_size": max_size,
        "max_items": max_items,
        "tolerance": tolerance,
        "lookahead": lookahead,
        "selection_window": selection_window,
        "width": width,
        "layers": layers,
        "num_heads": num_heads,
        "feedforward_width": feedforward_width,
        "score_chunk": score_chunk,
        "bins": bins,
        "epsilon": epsilon,
        "train_seed": train_seed,
        "val_seed": val_seed,
        "eval_seed": eval_seed,
        "train_steps_per_bin": train_steps_per_bin,
        "val_steps_per_bin": val_steps_per_bin,
        "train": train_summary,
        "val": val_summary,
    }
    (out_dir / "config.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-name", required=True)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--checkpoint", default="network.pt")
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--bins", type=int, default=64)
    parser.add_argument("--train-steps-per-bin", type=int, default=6250)
    parser.add_argument("--val-steps-per-bin", type=int, default=313)
    parser.add_argument("--train-seed", type=int, default=10_000)
    parser.add_argument("--val-seed", type=int, default=20_000)
    args = parser.parse_args()
    main(
        out_name=args.out_name,
        run_dir=args.run_dir,
        checkpoint=args.checkpoint,
        epsilon=args.epsilon,
        bins=args.bins,
        train_steps_per_bin=args.train_steps_per_bin,
        val_steps_per_bin=args.val_steps_per_bin,
        train_seed=args.train_seed,
        val_seed=args.val_seed,
    )
