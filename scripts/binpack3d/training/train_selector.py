"""Distill a selector from saved item scores and evaluate it with the original placer.

Run with ``uv run python scripts/binpack3d/training/train_selector.py
--run-name <name> --temperature <tau>``.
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

from binpack3d.distillation.selector_dataset import SelectorDataset
from binpack3d.distillation.selector_training import train_selector
from binpack3d.env.generators import UniformGenerator
from binpack3d.evaluation import EvaluationSet
from binpack3d.policies.placer import load_placer
from binpack3d.policies.selector import SelectorNetwork

DEFAULT_DATA_DIR = Path("runs/binpack3d/selector-data/pallet-2m-k10-m10")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--run-name", required=True, help="New run under runs/binpack3d"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--temperature",
        type=float,
        required=True,
        help="Teacher softmax temperature, 0 for tied winners only",
    )
    parser.add_argument("--lookahead", type=int, help="Check the dataset's k")
    parser.add_argument("--selection-window", type=int, help="Check the dataset's m")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--enc-layers", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument(
        "--feedforward-width", type=int, help="Defaults to twice the width"
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    name = Path(args.run_name)
    if not name.parts or name.is_absolute() or ".." in name.parts:
        raise ValueError("--run-name must name a run under runs/binpack3d")
    run_dir = Path("runs/binpack3d") / name
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists")

    data = json.loads((args.data_dir / "config.json").read_text())
    if data["kind"] != "selector":
        raise ValueError("expected a selector dataset")
    k, m = data["lookahead"], data["selection_window"]
    if args.lookahead not in (None, k) or args.selection_window not in (None, m):
        raise ValueError(f"dataset requires lookahead={k} and selection_window={m}")

    # Recreate the teacher's fixed item streams, including its parallel bin count.
    teacher = json.loads((Path(data["run_dir"]) / "config.json").read_text())
    bin_size = tuple(data["bin_size"])
    eval_set = EvaluationSet(
        bin_size=bin_size,
        max_items=data["max_items"],
        generator=UniformGenerator(data["min_size"], data["max_size"]),
        tolerance=data["tolerance"],
        seed=data["eval_seed"],
        num_bins=teacher["eval_bins"],
        episodes_per_bin=teacher["eval_episodes_per_bin"],
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    placer = load_placer(Path(data["placer_checkpoint"]), k, bin_size, device)
    torch.manual_seed(args.seed)
    if args.feedforward_width is None:
        args.feedforward_width = 2 * args.width
    selector = SelectorNetwork(
        lookahead=k,
        selection_window=m,
        width=args.width,
        num_encoder_layers=args.enc_layers,
        num_heads=args.num_heads,
        feedforward_width=args.feedforward_width,
    ).to(device)
    optimizer = torch.optim.AdamW(
        selector.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.min_learning_rate
    )

    train_data = SelectorDataset.load(args.data_dir / "train.pt")
    val_data = SelectorDataset.load(args.data_dir / "val.pt")
    for split, dataset in (("train", train_data), ("val", val_data)):
        print(
            f"{split}: {len(dataset.decision_indices)} decisions in "
            f"{dataset.num_states} states",
            flush=True,
        )

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    config = {
        **vars(args),
        "package": "binpack3d",
        "kind": "selector",
        "started": datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
        "uncommitted_changes": bool(changes),
        "device": device,
        "data_dir": str(args.data_dir),
        "teacher_run_dir": data["run_dir"],
        "teacher_checkpoint": data["checkpoint"],
        "placer_checkpoint": data["placer_checkpoint"],
        "train_decisions": len(train_data.decision_indices),
        "val_decisions": len(val_data.decision_indices),
        "lookahead": k,
        "selection_window": m,
        "bin_size": bin_size,
        "min_size": data["min_size"],
        "max_size": data["max_size"],
        "max_items": eval_set.max_items,
        "tolerance": eval_set.tolerance,
        "eval_seed": eval_set.seed,
        "eval_bins": eval_set.num_bins,
        "eval_episodes_per_bin": eval_set.episodes_per_bin,
    }
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    start = time.perf_counter()
    with SummaryWriter(str(run_dir)) as writer:
        train_selector(
            selector=selector,
            placer=placer,
            optimizer=optimizer,
            scheduler=scheduler,
            train_data=train_data,
            val_data=val_data,
            eval_set=eval_set,
            epochs=args.epochs,
            batch_size=args.batch_size,
            temperature=args.temperature,
            generator=torch.Generator().manual_seed(args.seed),
            writer=writer,
            checkpoint_dir=run_dir,
            eval_every=args.eval_every,
            save_every=args.save_every,
        )
    print(f"{device}: {time.perf_counter() - start:.1f} s for {args.epochs} epochs")


if __name__ == "__main__":
    main()
