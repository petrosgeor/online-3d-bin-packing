"""Collecting training data and turning it into value targets."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor

from binpack3d.env import BinPackingEnv, Observation
from binpack3d.indexing import candidate_parts_from_index
from binpack3d.placement import append_item, place_boxes, unknown_item

Policy = Callable[[Observation], Int64[Tensor, " B"]]
"""Anything that maps an observation to one candidate index per bin."""


@dataclass(frozen=True)
class Rollout:
    """Everything recorded in one collection round, indexed by ``(step, bin)``.

    A bin's episodes follow each other along the step dimension. Its last
    episode may be cut by the end of the rollout.

    The first three fields are the afterstate of each placement: the state right
    after the box is placed and before the next item arrives.
    """

    boxes: Float32[Tensor, "S B max_items 6"]
    """Box part of the afterstate: the placed boxes, the new one included."""
    count: Int64[Tensor, "S B"]
    """Number of placed boxes in the afterstate."""
    items: Float32[Tensor, "S B k 3"]
    """Item part of the afterstate: the k - 1 kept items, then a zero row for
    the item that has not arrived yet."""
    reward: Float32[Tensor, "S B"]
    """Reward of the placement."""
    done: Bool[Tensor, "S B"]
    """True where the placement ended the episode; false in the last row of a cut one."""


@dataclass(frozen=True)
class ValueDataset:
    """The training samples of one round: ``N`` pairs (afterstate, target)."""

    boxes: Float32[Tensor, "N max_items 6"]
    """Box part of each afterstate."""
    count: Int64[Tensor, " N"]
    """Number of placed boxes in each afterstate."""
    items: Float32[Tensor, "N k 3"]
    """Item part of each afterstate."""
    target: Float32[Tensor, " N"]
    """Fill gained from the afterstate to the end of its episode, bootstrapped if cut."""


def chosen_afterstates(
    obs: Observation,
    actions: Int64[Tensor, " B"],
    selection_window: int,
    bin_size: Float32[Tensor, " 3"],
) -> tuple[
    Float32[Tensor, "B max_items 6"],
    Int64[Tensor, " B"],
    Float32[Tensor, "B k 3"],
]:
    """Return each bin's afterstate for the candidate it is about to choose.

    ``actions[b]`` is a candidate index of bin ``b``. The afterstate is built
    with ``place_boxes`` and ``append_item``, the functions ``env.step`` uses,
    so its boxes are the boxes the environment has after the step. Its last
    item slot holds ``unknown_item``, where the environment shows the arriving
    item.

    Returns:
        The boxes, the counts and the items of the afterstates.

    Raises:
        ValueError: if a bin's mask does not allow its candidate.
    """
    B, max_items, _ = obs.boxes.shape
    rows = torch.arange(B, device=actions.device)

    # A candidate that is not valid has a zero row in obs.candidates, so placing
    # it would add an empty box without any error.
    allowed: Bool[Tensor, " B"] = obs.valid[rows, actions]
    if not allowed.all():
        bins = (~allowed).nonzero().flatten().tolist()
        raise ValueError(
            f"candidate is not valid for bins {bins} (see Observation.valid)"
        )

    # The action (item, box) of each bin: the item is read from the index, the
    # landed box is the row of the candidates.
    item_index: Int64[Tensor, " B"]
    item_index, _, _, _ = candidate_parts_from_index(
        actions, selection_window, max_items
    )
    landed: Float32[Tensor, "B 6"] = obs.candidates[rows, actions]

    # Place it. The reward is not needed here: env.step returns it.
    boxes_after: Float32[Tensor, "B max_items 6"]
    count_after: Int64[Tensor, " B"]
    kept: Float32[Tensor, "B k-1 3"]
    boxes_after, count_after, kept, _ = place_boxes(
        obs.boxes, obs.count, obs.items, item_index, landed, bin_size
    )

    # Fill the last slot: the arriving item is not known.
    items_after: Float32[Tensor, "B k 3"] = append_item(
        kept, unknown_item(B, kept.device)
    )
    return boxes_after, count_after, items_after


def collect_rollout(
    env: BinPackingEnv,
    policy: Policy,
    steps_per_bin: int,
    storage_device: torch.device | str = "cpu",
) -> Rollout:
    """Play ``steps_per_bin`` placements in every bin and record them.

    All bins are reset first, and bins that finish are restarted at once. The
    episode a bin is in when the rollout stops is cut: ``done`` is false in its
    last row.

    Raises:
        ValueError: if ``steps_per_bin`` is less than 1.
    """
    if steps_per_bin < 1:
        raise ValueError(f"steps_per_bin must be at least 1, got {steps_per_bin}")

    obs = env.reset()
    # One list per field of Rollout; each entry is the block of one step.
    boxes, counts, items, rewards, dones = [], [], [], [], []

    for _ in range(steps_per_bin):
        # Act, and build the afterstate each bin is about to reach.
        actions: Int64[Tensor, " B"] = policy(obs)
        boxes_after, count_after, items_after = chosen_afterstates(
            obs, actions, env.selection_window, env.bin_size
        )

        # Play the actions. The next observation is read after the reset.
        _, reward, done = env.step(actions)

        # Record the block of B rows.
        boxes.append(boxes_after.to(storage_device))
        counts.append(count_after.to(storage_device))
        items.append(items_after.to(storage_device))
        rewards.append(reward.to(storage_device))
        dones.append(done.to(storage_device))

        # Restart the bins whose episode just ended.
        obs = env.reset(done)

    return Rollout(
        boxes=torch.stack(boxes),
        count=torch.stack(counts),
        items=torch.stack(items),
        reward=torch.stack(rewards),
        done=torch.stack(dones),
    )


def bootstrapped_targets(
    reward: Float32[Tensor, "S B"],
    done: Bool[Tensor, "S B"],
    last_value: Float32[Tensor, " B"],
) -> Float32[Tensor, "S B"]:
    """Return the fill gained after each placement until its episode ends.

    Going backwards over the steps, ``target[s]`` is 0 if ``done[s]`` and
    ``reward[s + 1] + target[s + 1]`` otherwise. A cut episode starts the
    recursion from ``last_value``; where that is NaN, its targets are NaN.
    """
    S, _ = reward.shape
    target: Float32[Tensor, "S B"] = torch.empty_like(reward)

    # ``later`` holds reward[s + 1] + target[s + 1], the fill gained after
    # step s if the episode goes on. Nothing was played after the last step,
    # so it starts as last_value.
    later: Float32[Tensor, " B"] = last_value
    for s in reversed(range(S)):
        target[s] = torch.where(done[s], 0.0, later)
        later = reward[s] + target[s]
    return target


def value_dataset(rollout: Rollout, last_value: Float32[Tensor, " B"]) -> ValueDataset:
    """Compute the targets and flatten the rollout into ``N`` training samples.

    ``last_value`` is the collecting network's value of each bin's last
    afterstate, computed before training on this data. The last row of a cut
    bin is dropped, since its target would be ``last_value`` itself.

    Raises:
        ValueError: if a kept row has a NaN target.
    """
    target: Float32[Tensor, "S B"] = bootstrapped_targets(
        rollout.reward, rollout.done, last_value
    )

    # Keep every row, except the last row of a bin whose episode was cut:
    # done is false there, and the target is last_value itself.
    keep: Bool[Tensor, "S B"] = torch.ones_like(rollout.done)
    keep[-1] = rollout.done[-1]

    # Indexing with the (S, B) boolean mask replaces the first two dimensions
    # by one dimension N, the number of true entries.
    kept_target: Float32[Tensor, " N"] = target[keep]
    if kept_target.isnan().any():
        count = int(kept_target.isnan().sum())
        raise ValueError(
            f"{count} kept rows have a NaN target: last_value is NaN for a bin "
            "whose episode was cut"
        )

    return ValueDataset(
        boxes=rollout.boxes[keep],
        count=rollout.count[keep],
        items=rollout.items[keep],
        target=kept_target,
    )
