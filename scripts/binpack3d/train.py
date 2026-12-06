"""Train a 3D value network on 1.2 x 0.8 m pallets with uniform items (0.1 to 0.4 m).

Run with ``uv run python scripts/binpack3d/train.py --run-name <name>``. The settings
are the constants below; the flags override some of them (the bin height defaults
to 1.0 m). Logs, the trained weights and ``config.json`` (every setting and the
git commit) go to ``runs/binpack3d/<name>/``.
"""

import argparse
import json
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from binpack3d.env.environment import BinPackingEnv
from binpack3d.env.generators import UniformGenerator
from binpack3d.evaluation import EvaluationSet
from binpack3d.policy_iteration.placer import PlacerNetwork
from binpack3d.policy_iteration.training import train
from binpack3d.policy_iteration.value import ValueNetwork

# Problem. The pallet footprint is fixed; --bin-height sets the third side.
BIN_FOOTPRINT = (1.2, 0.8)
BIN_HEIGHT = 1.0
MIN_SIZE = 0.1
MAX_SIZE = 0.4
# Storage cap of each bin's box list, not a rule of the MDP (the value network
# has no count feature). Rule: about 2x the number of average items (mean
# volume 0.25^3 = 0.015625 m^3) that fill the bin 100%, so a strong learned
# policy will not hit the cap even on sequences of smaller items. A 1.0 m bin
# holds ~61 such items, so 120; a 2.0 m bin holds ~123, so --max-items 240.
MAX_ITEMS = 120
LOOKAHEAD = 3
SELECTION_WINDOW = 1

# Value network. The feed-forward width is 2 * WIDTH and there are 4 heads, so
# --width and --layers alone set the size.
WIDTH = 64
LAYERS = 2
NUM_HEADS = 4

# Collection and fitting.
BINS = 32
STEPS_PER_BIN = 400
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
ROUNDS = 50

# Evaluation and checkpointing.
EVAL_BINS = 32
EVAL_EPISODES_PER_BIN = 8
EVAL_EVERY = 5
SAVE_EVERY = 5

# Acting: afterstates the network scores in one call. Peak GPU memory grows
# with it; the speed does not change.
SCORE_CHUNK = 1024

# Seeds. The evaluation seed must differ from the training seed.
TRAIN_SEED = 0
EVAL_SEED = 1_000_000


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


def write_config(
    run_dir: Path,
    run_name: str,
    bin_size: tuple[float, float, float],
    max_items: int,
    rounds: int,
    lookahead: int,
    selection_window: int,
    width: int,
    layers: int,
    device: str,
    placer_checkpoint: Path | None = None,
) -> None:
    """Write ``config.json``: every setting of the run and the code it ran."""
    commit, uncommitted_changes = git_commit()
    config = {
        "package": "binpack3d",
        "run_name": run_name,
        "started": datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
        "device": device,
        "acting": "sequential" if placer_checkpoint is not None else "joint",
        "placer_checkpoint": (
            str(placer_checkpoint) if placer_checkpoint is not None else None
        ),
        "bin_size": bin_size,
        "min_size": MIN_SIZE,
        "max_size": MAX_SIZE,
        "max_items": max_items,
        "lookahead": lookahead,
        "selection_window": selection_window,
        "width": width,
        "layers": layers,
        "num_heads": NUM_HEADS,
        "feedforward_width": 2 * width,
        "bins": BINS,
        "steps_per_bin": STEPS_PER_BIN,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "rounds": rounds,
        "eval_bins": EVAL_BINS,
        "eval_episodes_per_bin": EVAL_EPISODES_PER_BIN,
        "eval_every": EVAL_EVERY,
        "save_every": SAVE_EVERY,
        "score_chunk": SCORE_CHUNK,
        "train_seed": TRAIN_SEED,
        "eval_seed": EVAL_SEED,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def main(
    run_name: str,
    rounds: int,
    lookahead: int,
    selection_window: int,
    width: int,
    layers: int,
    bin_height: float,
    max_items: int,
    placer_path: Path | None = None,
) -> None:
    """Build everything from the constants, train, and save the weights.

    Args:
        run_name: the name of the directory under ``runs/binpack3d/``. It may
            contain slashes (``<experiment>/<run>``). It must not exist yet.
        rounds: the number of training rounds.
        lookahead: number of visible items ``k``.
        selection_window: number of selectable items ``m`` (``1 <= m <= k``).
        width: token width ``D`` of the value network.
        layers: number of encoder layers of the value network.
        bin_height: height of the bin in metres; the footprint is
            ``BIN_FOOTPRINT``.
        max_items: capacity of each bin's box list.
        placer_path: optional path to a trained ``PlacerNetwork`` checkpoint
            for two-stage sequential acting.

    Raises:
        FileExistsError: if ``runs/binpack3d/<run_name>`` already exists.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bin_size = (*BIN_FOOTPRINT, bin_height)
    placer = (
        load_placer(placer_path, lookahead, bin_size, device)
        if placer_path is not None
        else None
    )

    run_dir = Path("runs") / "binpack3d" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    write_config(
        run_dir,
        run_name,
        bin_size,
        max_items,
        rounds,
        lookahead,
        selection_window,
        width,
        layers,
        device,
        placer_checkpoint=placer_path,
    )

    generator = UniformGenerator(min_size=MIN_SIZE, max_size=MAX_SIZE)
    env = BinPackingEnv(
        batch_size=BINS,
        bin_size=bin_size,
        max_items=max_items,
        lookahead=lookahead,
        selection_window=selection_window,
        generator=generator,
        seed=TRAIN_SEED,
        device=device,
    )
    eval_set = EvaluationSet(
        bin_size=bin_size,
        max_items=max_items,
        generator=generator,
        seed=EVAL_SEED,
        num_bins=EVAL_BINS,
        episodes_per_bin=EVAL_EPISODES_PER_BIN,
    )

    # Seeds the network's initial weights.
    torch.manual_seed(TRAIN_SEED)
    network = ValueNetwork(
        lookahead,
        selection_window,
        width=width,
        num_layers=layers,
        num_heads=NUM_HEADS,
        feedforward_width=2 * width,
    ).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)

    writer = SummaryWriter(str(run_dir))
    start = time.perf_counter()
    train(
        network=network,
        optimizer=optimizer,
        env=env,
        eval_set=eval_set,
        rounds=rounds,
        steps_per_bin=STEPS_PER_BIN,
        batch_size=BATCH_SIZE,
        eval_every=EVAL_EVERY,
        chunk_size=SCORE_CHUNK,
        generator=torch.Generator().manual_seed(TRAIN_SEED),
        writer=writer,
        checkpoint_dir=run_dir,
        save_every=SAVE_EVERY,
        placer=placer,
    )
    writer.close()

    print(f"device: {device}")
    print(f"total time: {time.perf_counter() - start:.1f} s for {rounds} rounds")
    if device == "cuda":
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"peak GPU memory allocated: {peak:.2f} GiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--lookahead", type=int, default=LOOKAHEAD)
    parser.add_argument("--selection-window", type=int, default=SELECTION_WINDOW)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--layers", type=int, default=LAYERS)
    parser.add_argument("--bin-height", type=float, default=BIN_HEIGHT)
    parser.add_argument("--max-items", type=int, default=MAX_ITEMS)
    parser.add_argument("--placer", type=Path, default=None)
    args = parser.parse_args()
    main(
        args.run_name,
        args.rounds,
        args.lookahead,
        args.selection_window,
        args.width,
        args.layers,
        args.bin_height,
        args.max_items,
        args.placer,
    )
