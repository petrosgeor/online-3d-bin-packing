"""Settings and episode statistics shared by the two distillation collectors."""

from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float32
from torch import Tensor

from binpack3d.env.environment import BinPackingEnv
from binpack3d.policy_iteration.value import ValueNetwork


@dataclass(frozen=True)
class CollectionStats:
    """The episodes that ended during one collection."""

    episodes_finished: int
    """Number of episodes that ended."""
    full_list_episodes: int
    """How many of them ended because the box list was full."""
    mean_finished_fill: float | None
    """Mean final fill of the episodes that ended; None if none ended."""

    @classmethod
    def from_episodes(
        cls,
        finished_fill: list[Float32[Tensor, " _"]],
        finished_full: list[Bool[Tensor, " _"]],
    ) -> "CollectionStats":
        """Summarize the bins that finished at each episode boundary."""
        if not finished_fill:
            return cls(0, 0, None)
        fill = torch.cat(finished_fill)
        full = torch.cat(finished_full)
        return cls(len(fill), int(full.sum()), float(fill.mean()))


def validate_collection(
    network: ValueNetwork,
    env: BinPackingEnv,
    steps_per_bin: int,
    epsilon: float,
    score_chunk: int,
) -> None:
    """Check the value teacher and collection settings before resetting the bins."""
    for name, value in (("steps_per_bin", steps_per_bin), ("score_chunk", score_chunk)):
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError(f"epsilon must be in 0..1, got {epsilon}")
    if (network.lookahead, network.selection_window) != (
        env.lookahead,
        env.selection_window,
    ):
        raise ValueError(
            f"network has lookahead {network.lookahead} and selection window "
            f"{network.selection_window}, env has {env.lookahead} and "
            f"{env.selection_window}"
        )
    network_device = next(network.parameters()).device
    env_device = env.bin_size.device
    if network_device != env_device:
        raise ValueError(f"network is on {network_device}, env is on {env_device}")
