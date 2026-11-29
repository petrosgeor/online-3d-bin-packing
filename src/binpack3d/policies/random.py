"""The uniformly random policy: any valid candidate, each equally likely."""

import torch
from jaxtyping import Bool, Int64
from torch import Tensor

from binpack3d.env.environment import Observation


def random_actions(obs: Observation, generator: torch.Generator) -> Int64[Tensor, " B"]:
    """One uniformly random valid candidate index per bin.

    Every valid candidate of ``obs.valid`` is equally likely. The draw runs on
    the CPU with ``generator``, which must be a CPU generator, so the same seed
    gives the same actions on every device. The actions are returned on the
    device of ``obs``.

    To use it as a ``Policy``, bind the generator:
    ``functools.partial(random_actions, generator=rng)``.

    Raises:
        ValueError: if a bin has no valid candidate.
    """
    valid: Bool[Tensor, "B C"] = obs.valid.cpu()
    has_valid: Bool[Tensor, " B"] = valid.any(dim=1)
    if not has_valid.all():
        bins = (~has_valid).nonzero().flatten().tolist()
        raise ValueError(f"bins {bins} have no valid candidate")

    # Weight 1 for every valid candidate and 0 for the rest, so the draw is
    # uniform over the valid ones.
    index: Int64[Tensor, " B"] = torch.multinomial(
        valid.float(), 1, generator=generator
    ).squeeze(1)
    return index.to(obs.valid.device)
