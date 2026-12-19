"""Evaluating a policy on a fixed set of item sequences."""

from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor

from binpack3d.env.environment import BinPackingEnv
from binpack3d.env.generators import ItemGenerator
from binpack3d.policies import Policy


@dataclass(frozen=True)
class EvaluationSet:
    """The numbers that define a fixed set of item sequences.

    The set is bin ``b``'s episode ``j`` for ``b < num_bins`` and
    ``j < episodes_per_bin``, drawn with ``seed``. Lookahead and selection
    window are not part of it, so policies with different k or m can be compared
    on the same sequences.
    """

    bin_size: tuple[float, float, float]
    """The bin sides ``(X, Y, Z)`` in metres."""
    max_items: int
    """Capacity of each bin's box list, and the length of each sequence."""
    generator: ItemGenerator
    """The item generator the sequences are drawn from."""
    tolerance: float = 1e-4
    """Pitch of the coordinate lattice in metres."""
    seed: int = 1_000_000
    """Base seed. Must differ from every training seed."""
    num_bins: int = 100
    """Number of bins played together. This is the chunk size of ``evaluate``."""
    episodes_per_bin: int = 10
    """Number of episodes each bin plays."""

    @property
    def num_episodes(self) -> int:
        """Size of the set: ``num_bins * episodes_per_bin``."""
        return self.num_bins * self.episodes_per_bin


@dataclass(frozen=True)
class Evaluation:
    """The outcome of every episode of an evaluation set, on the CPU.

    Entry ``j * num_bins + b`` is bin ``b``'s episode ``j``.
    """

    fill: Float32[Tensor, " n"]
    """Final fill ratio of each episode."""
    full_list: Bool[Tensor, " n"]
    """True where the episode ended because the box list was full
    (``count == max_items``): its fill is capped by storage, not by the
    policy."""


def evaluation_env(
    eval_set: EvaluationSet,
    lookahead: int,
    selection_window: int = 1,
    device: str | torch.device = "cpu",
) -> BinPackingEnv:
    """Return a new environment that will play the sequences of ``eval_set``.

    It must be new: a played environment has moved on to later episodes.
    """
    return BinPackingEnv(
        batch_size=eval_set.num_bins,
        bin_size=eval_set.bin_size,
        max_items=eval_set.max_items,
        lookahead=lookahead,
        generator=eval_set.generator,
        selection_window=selection_window,
        tolerance=eval_set.tolerance,
        seed=eval_set.seed,
        device=device,
    )


def evaluate(
    eval_set: EvaluationSet,
    policy: Policy,
    lookahead: int,
    selection_window: int = 1,
    device: str | torch.device = "cpu",
    *,
    log_every: int = 0,
) -> Evaluation:
    """Play ``policy`` on every sequence of ``eval_set`` and return the outcomes.

    Chunk ``j`` is episode ``j`` of every bin. Only the bins still playing are
    shown to ``policy``, so it gets ``n <= num_bins`` rows. When ``log_every``
    is positive, progress is printed every ``log_every`` steps and after each
    chunk.
    """
    if log_every < 0:
        raise ValueError(f"log_every must be nonnegative, got {log_every}")
    env = evaluation_env(eval_set, lookahead, selection_window, device)
    fills: list[Float32[Tensor, " num_bins"]] = []
    full_lists: list[Bool[Tensor, " num_bins"]] = []
    for chunk_idx in range(eval_set.episodes_per_bin):
        # Start the next chunk: every bin begins its next episode.
        obs = env.reset()
        step = 0

        # Play until every bin is done. Each step shows the policy only the
        # bins still playing and steps only those.
        while not env.done.all():
            step += 1
            bins_indices: Int64[Tensor, " n"] = (~env.done).nonzero().flatten()
            actions: Int64[Tensor, " n"] = policy(obs.subset(bins_indices))
            obs, _, _ = env.step(actions, bins_indices)
            if log_every > 0 and step % log_every == 0:
                print(
                    f"  chunk {chunk_idx + 1}/{eval_set.episodes_per_bin} | "
                    f"step {step} | active {len(bins_indices)}/{eval_set.num_bins}",
                    flush=True,
                )

        # Every bin is done and still holds its final boxes.
        fills.append(env.fill_ratio.cpu())
        full_lists.append((env.observation.count == eval_set.max_items).cpu())
        if log_every:
            print(
                f"chunk {chunk_idx + 1}/{eval_set.episodes_per_bin} done | "
                f"fill {fills[-1].mean().item():.4f} | full_list {full_lists[-1].sum().item()}",
                flush=True,
            )
    return Evaluation(fill=torch.cat(fills), full_list=torch.cat(full_lists))
