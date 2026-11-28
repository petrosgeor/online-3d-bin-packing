"""Evaluating a policy on a fixed set of item sequences."""

from dataclasses import dataclass

import torch
from jaxtyping import Float32, Int64
from torch import Tensor

from binpack2d.env.environment import BinPackingEnv
from binpack2d.env.generators import ItemGenerator
from binpack2d.policies import Policy


@dataclass(frozen=True)
class EvaluationSet:
    """The numbers that define a fixed set of item sequences.

    The set is bin ``b``'s episode ``j`` for ``b < num_bins`` and
    ``j < episodes_per_bin``, drawn with ``seed``. Lookahead and selection
    window are not part of it, so policies with different k or m can be compared
    on the same sequences.
    """

    height: int
    """Grid height H."""
    width: int
    """Grid width W."""
    generator: ItemGenerator
    """The item generator the sequences are drawn from."""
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
        height=eval_set.height,
        width=eval_set.width,
        lookahead=lookahead,
        selection_window=selection_window,
        generator=eval_set.generator,
        seed=eval_set.seed,
        device=device,
    )


def evaluate(
    eval_set: EvaluationSet,
    policy: Policy,
    lookahead: int,
    selection_window: int = 1,
    device: str | torch.device = "cpu",
) -> Float32[Tensor, " n"]:
    """Play ``policy`` on every sequence of ``eval_set`` and return the fills.

    Chunk ``j`` is episode ``j`` of every bin. Only the bins still playing are
    shown to ``policy``, so it gets ``n <= num_bins`` rows.

    Returns:
        ``num_episodes`` final fills on the CPU; entry ``j * num_bins + b`` is
        bin ``b``'s episode ``j``.
    """
    env = evaluation_env(eval_set, lookahead, selection_window, device)
    fills: list[Float32[Tensor, " num_bins"]] = []
    for _ in range(eval_set.episodes_per_bin):
        # Start the next chunk: every bin begins its next episode.
        obs = env.reset()
        while not env.done.all():
            bins_indices: Int64[Tensor, " n"] = (~env.done).nonzero().flatten()
            actions: Int64[Tensor, "n 3"] = policy(obs.subset(bins_indices))
            obs, _, _ = env.step(actions, bins_indices)
        # Every bin is done and still holds its final grid.
        fills.append(env.fill_ratio.cpu())
    return torch.cat(fills)
