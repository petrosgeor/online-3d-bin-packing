"""A learned item selector followed by a conditional placement policy."""

import torch
from jaxtyping import Float32, Int64
from torch import Tensor

from binpack3d.env.environment import Observation
from binpack3d.env.indexing import candidate_count
from binpack3d.policies.placer import PlacerNetwork, placer_actions
from binpack3d.policies.selector import SelectorNetwork


@torch.no_grad()
def factorized_actions(
    selector: SelectorNetwork,
    placer: PlacerNetwork,
    obs: Observation,
    bin_size: Float32[Tensor, " 3"],
) -> Int64[Tensor, " B"]:
    """Select an item, then return its best flat placement index in each live bin."""
    B, max_items, _ = obs.boxes.shape
    m = selector.selection_window
    if (
        selector.lookahead != placer.lookahead
        or obs.items.shape[1] != selector.lookahead
    ):
        raise ValueError(
            "selector, placer and observation must have the same lookahead"
        )
    C = candidate_count(m, max_items)
    if obs.valid.shape != (B, C) or obs.candidates.shape != (B, C, 6):
        raise ValueError("candidate table must match selection window and box capacity")

    feasible = obs.valid.reshape(B, m, -1).any(dim=-1)
    if not feasible.any(dim=1).all():
        raise ValueError("each bin must have a feasible item")
    logits = selector(obs.boxes, obs.count, obs.items, feasible, bin_size)
    selected_items = logits.argmax(dim=-1)
    return placer_actions(
        placer, obs, bin_size, item_slot=selected_items, selection_window=m
    )
