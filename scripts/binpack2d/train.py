"""Train a value network on 30x30 bins with uniform items of sides 2 to 6.

Run with ``uv run python scripts/binpack2d/train.py --run-name <name>``. The settings
are the constants below. Logs and the trained weights go to
``runs/<name>/``.
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from binpack2d.env.environment import BinPackingEnv
from binpack2d.env.generators import UniformGenerator
from binpack2d.evaluation import EvaluationSet
from binpack2d.policy_iteration.training import train
from binpack2d.policy_iteration.value import ValueNetwork

# Problem.
HEIGHT = 30
WIDTH = 30
MIN_SIZE = 2
MAX_SIZE = 6
LOOKAHEAD = 3
SELECTION_WINDOW = 1

# Collection and fitting.
BINS = 32
STEPS_PER_BIN = 400
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
ROUNDS = 25

# Evaluation and checkpointing.
EVAL_BINS = 32
EVAL_EPISODES_PER_BIN = 8
EVAL_EVERY = 5
SAVE_EVERY = 5

# Acting: afterstates the network scores in one call. Peak GPU memory grows
# with it; the speed does not change.
SCORE_CHUNK = 2048

# Seeds. The evaluation seed must differ from the training seed.
TRAIN_SEED = 0
EVAL_SEED = 1_000_000


def main(
    run_name: str,
    rounds: int,
    lookahead: int,
    selection_window: int,
) -> None:
    """Build everything from the constants, train, and save the weights.

    Args:
        run_name: the name of the directory under ``runs/``. It must not
            exist yet.
        rounds: the number of training rounds.
        lookahead: number of visible items ``k``.
        selection_window: number of selectable items ``m`` (``1 <= m <= k``).

    Raises:
        FileExistsError: if ``runs/<run_name>`` already exists.
    """
    run_dir = Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    generator = UniformGenerator(min_size=MIN_SIZE, max_size=MAX_SIZE)
    env = BinPackingEnv(
        batch_size=BINS,
        height=HEIGHT,
        width=WIDTH,
        lookahead=lookahead,
        selection_window=selection_window,
        generator=generator,
        seed=TRAIN_SEED,
        device=device,
    )
    eval_set = EvaluationSet(
        height=HEIGHT,
        width=WIDTH,
        generator=generator,
        seed=EVAL_SEED,
        num_bins=EVAL_BINS,
        episodes_per_bin=EVAL_EPISODES_PER_BIN,
    )

    # Seeds the network's initial weights.
    torch.manual_seed(TRAIN_SEED)
    network = ValueNetwork(lookahead).to(device)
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
    args = parser.parse_args()
    main(args.run_name, args.rounds, args.lookahead, args.selection_window)
