"""Train a 3D placer network offline by KL distillation from a PolicyDataset.

Run with ``uv run python scripts/binpack3d/train_placer.py --run-name <name>``.
Reads problem settings and evaluation metadata from ``<data-dir>/config.json``,
loads ``train.pt`` and ``val.pt``, and writes ``config.json``, TensorBoard logs
and checkpoints to ``runs/binpack3d/<run-name>/``.
"""

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

from binpack3d.env.candidates import snap_to_lattice
from binpack3d.env.generators import UniformGenerator
from binpack3d.evaluation import EvaluationSet
from binpack3d.policy_iteration.distillation import PolicyDataset
from binpack3d.policy_iteration.placer import PlacerNetwork
from binpack3d.policy_iteration.placer_training import train_placer

DEFAULT_DATA_DIR = Path("runs/binpack3d/policy-data/pallet-2m-k10-m1")

# Placer network defaults. Feed-forward width is 2 * WIDTH.
WIDTH = 128
ENC_LAYERS = 3
DEC_LAYERS = 2
NUM_HEADS = 4

# Optimization defaults.
EPOCHS = 30
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
MIN_LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4
TEMPERATURE = 0.003

# Evaluation, checkpointing and seeding.
EVAL_EVERY = 2
SAVE_EVERY = 5
SEED = 0
DEFAULT_EVAL_BINS = 32
DEFAULT_EVAL_EPISODES_PER_BIN = 8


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


def load_eval_counts(data_config: dict) -> tuple[int, int]:
    """Read ``(eval_bins, eval_episodes_per_bin)`` from the teacher run's config."""
    teacher_dir = data_config.get("run_dir")
    if teacher_dir is not None:
        teacher_config_path = Path(teacher_dir) / "config.json"
        if teacher_config_path.exists():
            teacher_config = json.loads(teacher_config_path.read_text())
            return (
                int(teacher_config.get("eval_bins", DEFAULT_EVAL_BINS)),
                int(
                    teacher_config.get(
                        "eval_episodes_per_bin", DEFAULT_EVAL_EPISODES_PER_BIN
                    )
                ),
            )
    return DEFAULT_EVAL_BINS, DEFAULT_EVAL_EPISODES_PER_BIN


def main(
    run_name: str,
    data_dir: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    temperature: float,
    width: int,
    enc_layers: int,
    dec_layers: int,
    num_heads: int,
    eval_every: int,
    save_every: int,
    seed: int,
) -> None:
    """Load offline distillation splits, train ``PlacerNetwork``, and save outputs."""
    data_config = json.loads((data_dir / "config.json").read_text())
    selection_window = int(data_config["selection_window"])
    if selection_window != 1:
        raise ValueError(
            f"train_placer.py expects a selection_window == 1 dataset, "
            f"got {selection_window} in {data_dir / 'config.json'}"
        )

    lookahead = int(data_config["lookahead"])
    raw_bin_size = data_config["bin_size"]
    bin_size = (
        float(raw_bin_size[0]),
        float(raw_bin_size[1]),
        float(raw_bin_size[2]),
    )
    min_size = float(data_config["min_size"])
    max_size = float(data_config["max_size"])
    max_items = int(data_config["max_items"])
    tolerance = float(data_config.get("tolerance", 1e-4))
    eval_seed = int(data_config["eval_seed"])
    eval_bins, eval_episodes_per_bin = load_eval_counts(data_config)

    run_dir = Path("runs") / "binpack3d" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    commit, uncommitted_changes = git_commit()
    feedforward_width = 2 * width
    config = {
        "package": "binpack3d",
        "kind": "placer",
        "run_name": run_name,
        "started": datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
        "device": device,
        "data_dir": str(data_dir),
        "teacher_run_dir": data_config.get("run_dir"),
        "bin_size": bin_size,
        "min_size": min_size,
        "max_size": max_size,
        "max_items": max_items,
        "tolerance": tolerance,
        "lookahead": lookahead,
        "selection_window": selection_window,
        "width": width,
        "enc_layers": enc_layers,
        "dec_layers": dec_layers,
        "num_heads": num_heads,
        "feedforward_width": feedforward_width,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "min_learning_rate": MIN_LEARNING_RATE,
        "weight_decay": weight_decay,
        "temperature": temperature,
        "eval_seed": eval_seed,
        "eval_bins": eval_bins,
        "eval_episodes_per_bin": eval_episodes_per_bin,
        "eval_every": eval_every,
        "save_every": save_every,
        "seed": seed,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    train_data = PolicyDataset.load(data_dir / "train.pt")
    val_data = PolicyDataset.load(data_dir / "val.pt")
    print(
        f"loaded {data_dir}: train={train_data.num_states} states, "
        f"val={val_data.num_states} states (device={device})",
        flush=True,
    )

    torch.manual_seed(seed)
    network = PlacerNetwork(
        lookahead=lookahead,
        width=width,
        num_encoder_layers=enc_layers,
        num_decoder_layers=dec_layers,
        num_heads=num_heads,
        feedforward_width=feedforward_width,
    ).to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=MIN_LEARNING_RATE)

    snapped_bin_size = snap_to_lattice(
        torch.tensor(bin_size, dtype=torch.float32, device=device), tolerance
    )
    eval_set = EvaluationSet(
        bin_size=bin_size,
        max_items=max_items,
        generator=UniformGenerator(min_size, max_size),
        tolerance=tolerance,
        seed=eval_seed,
        num_bins=eval_bins,
        episodes_per_bin=eval_episodes_per_bin,
    )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    writer = SummaryWriter(str(run_dir))
    start = time.perf_counter()
    try:
        train_placer(
            network=network,
            optimizer=optimizer,
            scheduler=scheduler,
            train_data=train_data,
            val_data=val_data,
            bin_size=snapped_bin_size,
            eval_set=eval_set,
            epochs=epochs,
            batch_size=batch_size,
            temperature=temperature,
            eval_every=eval_every,
            save_every=save_every,
            generator=torch.Generator().manual_seed(seed),
            writer=writer,
            checkpoint_dir=run_dir,
        )
    finally:
        writer.close()

    print(f"device: {device}")
    print(f"total time: {time.perf_counter() - start:.1f} s for {epochs} epochs")
    if device == "cuda":
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"peak GPU memory allocated: {peak:.2f} GiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--enc-layers", type=int, default=ENC_LAYERS)
    parser.add_argument("--dec-layers", type=int, default=DEC_LAYERS)
    parser.add_argument("--num-heads", type=int, default=NUM_HEADS)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    main(
        run_name=args.run_name,
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        temperature=args.temperature,
        width=args.width,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        num_heads=args.num_heads,
        eval_every=args.eval_every,
        save_every=args.save_every,
        seed=args.seed,
    )
