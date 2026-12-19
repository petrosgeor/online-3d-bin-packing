"""Compare the base policy with box-order search and optional neural rollout.

Use --standalone for the selector and placer alone. The --aspect-beta transform
applies only to actual arrivals. Search and rollout keep the training mean.

Run with ``uv run python scripts/binpack3d/evaluation/eval_lookahead.py --depth 1``.
Reads model architecture, problem dimensions, placer checkpoint (unless
overridden by ``--placer``) and evaluation set settings from
``<run-dir>/config.json``. Each lookahead step uses the frozen placer to choose
one placement per feasible window box and fills newly revealed lookahead slots
with the mean item ``(min_size + max_size) / 2`` snapped to the lattice.
With a positive ``--rollout-horizon``, the selector and the same placer
continue each leaf under mean arrivals before the value estimate. With
``--out-dir``, the settings and the fill of every episode go to
``<out-dir>/result.json`` once the evaluation has finished.
"""

import argparse
import json
import subprocess
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import torch
from jaxtyping import Float32
from torch import Tensor

from binpack3d.env.candidates import snap_to_lattice
from binpack3d.env.generators import AspectRatioGenerator, UniformGenerator
from binpack3d.evaluation import EvaluationSet, evaluate
from binpack3d.planning.lookahead import box_lookahead_actions
from binpack3d.policies import Policy
from binpack3d.policies.factorized import factorized_actions
from binpack3d.policies.placer import load_placer
from binpack3d.policies.selector import load_selector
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


def main(
    run_dir: Path,
    checkpoint: str,
    placer: Path | None,
    depth: int,
    search_chunk: int,
    episodes_per_bin: int | None,
    out_dir: Path | None,
    selector: Path | None = None,
    rollout_horizon: int = 0,
    aspect_beta: float = 1.0,
    standalone: bool = False,
    log_every: int = 0,
) -> None:
    """Evaluate the frozen networks on the value run's fixed item sequences."""
    if out_dir is not None and out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists")
    if depth < 1:
        raise ValueError(f"depth must be at least 1, got {depth}")
    if rollout_horizon < 0:
        raise ValueError("--rollout-horizon must be nonnegative")
    if standalone and (depth != 1 or rollout_horizon != 0):
        raise ValueError("--standalone cannot be combined with search or rollout")
    if (standalone or rollout_horizon > 0) and selector is None:
        raise ValueError(
            "--standalone and positive --rollout-horizon require --selector"
        )
    if search_chunk < 1:
        raise ValueError(f"search_chunk must be at least 1, got {search_chunk}")
    if log_every < 0:
        raise ValueError(f"log_every must be nonnegative, got {log_every}")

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
    generator = AspectRatioGenerator(UniformGenerator(min_size, max_size), aspect_beta)
    eval_set = EvaluationSet(
        bin_size=bin_size,
        max_items=int(config["max_items"]),
        generator=generator,
        tolerance=tolerance,
        seed=int(config["eval_seed"]),
        num_bins=int(config["eval_bins"]),
        episodes_per_bin=num_episodes_per_bin,
    )

    placer_network = load_placer(placer_path, lookahead, bin_size, device)

    eval_bin_size: Float32[Tensor, " 3"] = snap_to_lattice(
        torch.tensor(eval_set.bin_size, dtype=torch.float32, device=device),
        eval_set.tolerance,
    )

    mean_item: Float32[Tensor, " 3"] | None = None
    base_policy: Policy | None = None
    if selector is not None and (standalone or rollout_horizon > 0):
        selector_network = load_selector(
            selector, lookahead, selection_window, bin_size, device
        )
        base_policy = partial(
            factorized_actions, selector_network, placer_network, bin_size=eval_bin_size
        )

    policy: Policy
    if standalone:
        assert base_policy is not None
        policy = base_policy
    else:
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

        mean_item = snap_to_lattice(
            torch.full(
                (3,), (min_size + max_size) / 2, dtype=torch.float32, device=device
            ),
            eval_set.tolerance,
        )

        policy = partial(
            box_lookahead_actions,
            network,
            placer_network,
            selection_window=selection_window,
            bin_size=eval_bin_size,
            tolerance=eval_set.tolerance,
            mean_item=mean_item,
            depth=depth,
            score_chunk=score_chunk,
            search_chunk=search_chunk,
            base_policy=base_policy,
            rollout_horizon=rollout_horizon,
        )

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    mode = "standalone" if standalone else f"l{depth}-h{rollout_horizon}"
    print(
        f"evaluating {mode} | aspect_beta={aspect_beta:g} | "
        f"episodes={eval_set.num_episodes} | device={device}",
        flush=True,
    )
    start = time.perf_counter()
    result = evaluate(
        eval_set, policy, lookahead, selection_window, device, log_every=log_every
    )
    elapsed = time.perf_counter() - start

    mean_fill = result.fill.mean().item()
    full_list_count = int(result.full_list.sum().item())
    peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None
    if not standalone:
        print(f"value: {run_dir / checkpoint}")
    print(f"placer: {placer_path}")
    if base_policy is not None:
        print(f"selector: {selector}")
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
            "checkpoint": None if standalone else checkpoint,
            "policy": "standalone" if standalone else "lookahead",
            "aspect_beta": aspect_beta,
            "placer": str(placer_path),
            "selector": str(selector) if base_policy is not None else None,
            "lookahead": lookahead,
            "selection_window": selection_window,
            "depth": None if standalone else depth,
            "rollout_horizon": None if standalone else rollout_horizon,
            "score_chunk": score_chunk,
            "search_chunk": search_chunk,
            "mean_item": None if mean_item is None else mean_item.tolist(),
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
    parser.add_argument(
        "--depth", type=int, default=1, help="Explicit box choices (ell)"
    )
    parser.add_argument(
        "--rollout-horizon", type=int, default=0, help="Policy steps per leaf (H)"
    )
    parser.add_argument(
        "--selector",
        type=Path,
        help="Selector checkpoint, required for H > 0 or --standalone",
    )
    parser.add_argument(
        "--aspect-beta",
        type=float,
        default=1.0,
        help="Volume-preserving aspect-ratio exponent (1.0 leaves items unchanged)",
    )
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="Evaluate selector + placer directly without loading the value network",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=0,
        help="Print evaluation progress every N steps and after each chunk (0 disables)",
    )
    parser.add_argument("--search-chunk", type=int, default=32)
    parser.add_argument("--episodes-per-bin", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    main(
        run_dir=args.run_dir,
        checkpoint=args.checkpoint,
        placer=args.placer,
        depth=args.depth,
        rollout_horizon=args.rollout_horizon,
        selector=args.selector,
        aspect_beta=args.aspect_beta,
        standalone=args.standalone,
        log_every=args.log_every,
        search_chunk=args.search_chunk,
        episodes_per_bin=args.episodes_per_bin,
        out_dir=args.out_dir,
    )
