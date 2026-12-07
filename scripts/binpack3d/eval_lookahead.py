"""Evaluate certainty-equivalence box-order lookahead on a trained 3D value network.

Run with ``uv run python scripts/binpack3d/eval_lookahead.py --depth 1``.
Reads model architecture, problem dimensions, placer checkpoint (unless
overridden by ``--placer``) and evaluation set settings from
``<run-dir>/config.json``. Each lookahead step uses the frozen placer to choose
one placement per feasible window box and fills newly revealed lookahead slots
with the mean item ``(min_size + max_size) / 2`` snapped to the lattice. With
``--out-dir``, the settings and the fill of every episode go to
``<out-dir>/result.json`` once the evaluation has finished.
"""

import argparse
import json
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
from jaxtyping import Float32, Int64
from torch import Tensor

from binpack3d.env.candidates import snap_to_lattice
from binpack3d.env.environment import Observation
from binpack3d.env.generators import UniformGenerator
from binpack3d.evaluation import EvaluationSet, evaluate
from binpack3d.policy_iteration.lookahead import box_lookahead_actions
from binpack3d.policy_iteration.placer import PlacerNetwork
from binpack3d.policy_iteration.value import ValueNetwork

DEFAULT_RUN_DIR = Path("runs/binpack3d/pallet-2m-k10/m10")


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


def load_placer(
    checkpoint_path: Path,
    lookahead: int,
    bin_size: tuple[float, float, float],
    device: str,
) -> PlacerNetwork:
    """Load a frozen ``PlacerNetwork`` from ``checkpoint_path`` and check its config."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"placer checkpoint not found: {checkpoint_path}")
    config_path = checkpoint_path.parent / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"placer config not found: {config_path}")

    cfg = json.loads(config_path.read_text())
    placer_lookahead = int(cfg["lookahead"])
    if placer_lookahead != lookahead:
        raise ValueError(
            f"placer has lookahead {placer_lookahead}, run requested {lookahead}"
        )
    placer_bin = cfg["bin_size"]
    if len(placer_bin) != 3 or not all(
        math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-6)
        for a, b in zip(placer_bin, bin_size)
    ):
        raise ValueError(
            f"placer has bin_size {tuple(placer_bin)}, run requested {bin_size}"
        )

    placer = PlacerNetwork(
        lookahead=placer_lookahead,
        width=int(cfg["width"]),
        num_encoder_layers=int(cfg["enc_layers"]),
        num_decoder_layers=int(cfg["dec_layers"]),
        num_heads=int(cfg["num_heads"]),
        feedforward_width=int(cfg["feedforward_width"]),
    ).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    placer.load_state_dict(state_dict)
    placer.eval()
    placer.requires_grad_(False)
    return placer


def main(
    run_dir: Path,
    checkpoint: str,
    placer: Path | None,
    depth: int,
    search_chunk: int,
    episodes_per_bin: int | None,
    out_dir: Path | None,
) -> None:
    """Load a value network and frozen placer and evaluate box-order lookahead."""
    if out_dir is not None and out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists")
    if depth < 1:
        raise ValueError(f"depth must be at least 1, got {depth}")
    if search_chunk < 1:
        raise ValueError(f"search_chunk must be at least 1, got {search_chunk}")

    started = datetime.now().isoformat(timespec="seconds")
    commit, uncommitted_changes = git_commit()

    config = json.loads((run_dir / "config.json").read_text())
    if placer is None:
        raw_placer = config.get("placer_checkpoint")
        if not raw_placer:
            raise ValueError(
                f"{run_dir / 'config.json'} has no placer_checkpoint; pass --placer"
            )
        placer_path = Path(raw_placer)
    else:
        placer_path = placer

    lookahead = int(config["lookahead"])
    selection_window = int(config["selection_window"])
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
    network.requires_grad_(False)

    placer_network = load_placer(placer_path, lookahead, bin_size, device)

    eval_bin_size: Float32[Tensor, " 3"] = snap_to_lattice(
        torch.tensor(eval_set.bin_size, dtype=torch.float32, device=device),
        eval_set.tolerance,
    )
    mean_item: Float32[Tensor, " 3"] = snap_to_lattice(
        torch.full((3,), (min_size + max_size) / 2, dtype=torch.float32, device=device),
        eval_set.tolerance,
    )

    def policy(obs: Observation) -> Int64[Tensor, " B"]:
        return box_lookahead_actions(
            network=network,
            placer=placer_network,
            obs=obs,
            selection_window=selection_window,
            bin_size=eval_bin_size,
            tolerance=eval_set.tolerance,
            mean_item=mean_item,
            depth=depth,
            score_chunk=score_chunk,
            search_chunk=search_chunk,
        )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    result = evaluate(eval_set, policy, lookahead, selection_window, device)
    elapsed = time.perf_counter() - start

    mean_fill = result.fill.mean().item()
    full_list_count = int(result.full_list.sum().item())
    peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None
    print(f"device: {device}")
    print(f"run: {run_dir / checkpoint}")
    print(f"placer: {placer_path}")
    print(
        f"depth: {depth}, search_chunk: {search_chunk}, "
        f"episodes: {eval_set.num_episodes}"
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
            "placer": str(placer_path),
            "lookahead": lookahead,
            "selection_window": selection_window,
            "depth": depth,
            "score_chunk": score_chunk,
            "search_chunk": search_chunk,
            "mean_item": mean_item.tolist(),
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
    parser.add_argument("--placer", type=Path, default=None)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--search-chunk", type=int, default=32)
    parser.add_argument("--episodes-per-bin", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    main(
        run_dir=args.run_dir,
        checkpoint=args.checkpoint,
        placer=args.placer,
        depth=args.depth,
        search_chunk=args.search_chunk,
        episodes_per_bin=args.episodes_per_bin,
        out_dir=args.out_dir,
    )
