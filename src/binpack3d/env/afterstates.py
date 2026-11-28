"""Afterstates: a state right after one candidate is placed, before the next item arrives."""

from jaxtyping import Bool, Float32, Int64
from torch import Tensor

from binpack3d.env.environment import Observation
from binpack3d.env.indexing import candidate_parts_from_index
from binpack3d.env.placement import append_item, place_boxes, unknown_item


def candidate_afterstates(
    obs: Observation,
    bin_index: Int64[Tensor, " N"],
    candidate_index: Int64[Tensor, " N"],
    selection_window: int,
    bin_size: Float32[Tensor, " 3"],
) -> tuple[
    Float32[Tensor, "N max_items 6"],
    Int64[Tensor, " N"],
    Float32[Tensor, "N k 3"],
    Float32[Tensor, " N"],
]:
    """Return the afterstate and the reward of each (bin, candidate) pair.

    Pair ``n`` is candidate ``candidate_index[n]`` of bin ``bin_index[n]``. A
    bin may appear in any number of pairs: once to record the candidate it
    chose, or once per valid candidate to score them all.

    For a bin with state ``s`` and the action ``a = (item, box)`` that the
    candidate names, row ``n`` is ``(x, reward) = place(s, a)``. It is built
    with ``place_boxes`` and ``append_item``, the functions ``env.step`` uses,
    so its boxes are the boxes the environment has after that step. Its last
    item slot holds ``unknown_item``, where the environment shows the arriving
    item. The observation is not modified.

    Returns:
        The boxes, the counts and the items of the ``N`` afterstates, and the
        reward of each placement.

    Raises:
        ValueError: if a bin's mask does not allow one of its candidates.
    """
    N = bin_index.shape[0]
    max_items = obs.boxes.shape[1]

    # A candidate that is not valid has a zero row in obs.candidates, so placing
    # it would add an empty box without any error.
    allowed: Bool[Tensor, " N"] = obs.valid[bin_index, candidate_index]
    if not allowed.all():
        bins = bin_index[~allowed].unique().tolist()
        raise ValueError(
            f"candidate is not valid for bins {bins} (see Observation.valid)"
        )

    # The item of each action is read from the candidate index.
    item_index: Int64[Tensor, " N"]
    item_index, _, _, _ = candidate_parts_from_index(
        candidate_index, selection_window, max_items
    )

    # Give each pair its own bin's state: a bin with several pairs is
    # repeated. Indexing with a tensor copies, so obs is not modified.
    boxes: Float32[Tensor, "N max_items 6"] = obs.boxes[bin_index]
    count: Int64[Tensor, " N"] = obs.count[bin_index]
    items: Float32[Tensor, "N k 3"] = obs.items[bin_index]
    # The landed box of each pair: one row of its bin's candidate table.
    landed: Float32[Tensor, "N 6"] = obs.candidates[bin_index, candidate_index]

    # Place it.
    boxes_after: Float32[Tensor, "N max_items 6"]
    count_after: Int64[Tensor, " N"]
    kept: Float32[Tensor, "N k-1 3"]
    reward: Float32[Tensor, " N"]
    boxes_after, count_after, kept, reward = place_boxes(
        boxes, count, items, item_index, landed, bin_size
    )

    # Fill the last slot: the arriving item is not known.
    items_after: Float32[Tensor, "N k 3"] = append_item(
        kept, unknown_item(N, kept.device)
    )
    return boxes_after, count_after, items_after, reward
