"""Policies that need no training, and the type every policy has."""

from collections.abc import Callable

from jaxtyping import Int64
from torch import Tensor

from binpack2d.env.environment import Observation

Policy = Callable[[Observation], Int64[Tensor, "B 3"]]
"""Anything that maps an observation to one ``(item_index, row, col)`` per bin."""

__all__ = ["Policy"]
