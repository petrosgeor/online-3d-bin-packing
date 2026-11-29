"""The uniformly random policy: any valid placement, each equally likely."""

import torch
from jaxtyping import Bool, Int64
from torch import Tensor

from binpack2d.env.environment import Observation


def random_actions(
    obs: Observation, generator: torch.Generator
) -> Int64[Tensor, "B 3"]:
    """One uniformly random valid placement per bin, as ``(item_index, row, col)``.

    Every valid entry of ``obs.mask`` is equally likely. The draw runs on the
    CPU with ``generator``, which must be a CPU generator, so the same seed
    gives the same actions on every device. The actions are returned on the
    device of ``obs``.

    To use it as a ``Policy``, bind the generator:
    ``functools.partial(random_actions, generator=rng)``.

    Raises:
        ValueError: if a bin has no valid placement.
    """
    H, W = obs.mask.shape[2:]
    valid: Bool[Tensor, "B m*H*W"] = obs.mask.flatten(start_dim=1).cpu()
    has_valid: Bool[Tensor, " B"] = valid.any(dim=1)
    if not has_valid.all():
        bins = (~has_valid).nonzero().flatten().tolist()
        raise ValueError(f"bins {bins} have no valid placement")

    # Weight 1 for every valid placement and 0 for the rest, so the draw is
    # uniform over the valid ones.
    index: Int64[Tensor, " B"] = torch.multinomial(
        valid.float(), 1, generator=generator
    ).squeeze(1)

    # Invert the flattening: entry (i, r, c) is at position i * H * W + r * W + c.
    item_index: Int64[Tensor, " B"] = index // (H * W)
    row: Int64[Tensor, " B"] = (index % (H * W)) // W
    col: Int64[Tensor, " B"] = index % W
    return torch.stack([item_index, row, col], dim=1).to(obs.mask.device)
