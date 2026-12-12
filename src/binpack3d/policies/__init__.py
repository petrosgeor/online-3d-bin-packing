"""Random and learned packing policies and their common action interface."""

from collections.abc import Callable

from jaxtyping import Int64
from torch import Tensor

from binpack3d.env.environment import Observation

Policy = Callable[[Observation], Int64[Tensor, " B"]]
"""Anything that maps an observation to one candidate index per bin."""

__all__ = ["Policy"]
