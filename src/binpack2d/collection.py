"""Collecting training data and turning it into value targets."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float32, Int64, UInt8
from torch import Tensor

from binpack2d.env import BinPackingEnv, Observation
from binpack2d.placement import append_item, place_items, unknown_item

Policy = Callable[[Observation], Int64[Tensor, "B 3"]]
"""Anything that maps an observation to one ``(item_index, row, col)`` per bin."""


@dataclass(frozen=True)
class Rollout:
    """Everything recorded in one collection round, indexed by ``(step, bin)``.

    A bin's episodes follow each other along the step dimension. Its last
    episode may be cut by the end of the rollout.
    """

    grid: UInt8[Tensor, "S B H W"]
    """Grid part of the afterstate: the grid right after the placement."""
    items: Int64[Tensor, "S B k 2"]
    """Item part of the afterstate, as the value network receives it."""
    reward: Float32[Tensor, "S B"]
    """Reward of the placement."""
    done: Bool[Tensor, "S B"]
    """True where the placement ended the episode; false in the last row of a cut one."""


@dataclass(frozen=True)
class ValueDataset:
    """The training samples of one round: ``N`` pairs (afterstate, target)."""

    grid: UInt8[Tensor, "N H W"]
    """Grid part of each afterstate."""
    items: Int64[Tensor, "N k 2"]
    """Item part of each afterstate."""
    target: Float32[Tensor, " N"]
    """Fill gained from the afterstate to the end of its episode, bootstrapped if cut."""


def chosen_afterstates(
    obs: Observation, actions: Int64[Tensor, "B 3"]
) -> tuple[UInt8[Tensor, "B H W"], Int64[Tensor, "B k 2"]]:
    """Return each bin's afterstate for the action it is about to take.

    The last item slot is filled the same way ``one_step_scores`` fills it, so a
    stored afterstate is what the network sees when it scores that placement.
    """
    B = actions.shape[0]
    item_index: Int64[Tensor, " B"] = actions[:, 0]
    row: Int64[Tensor, " B"] = actions[:, 1]
    col: Int64[Tensor, " B"] = actions[:, 2]

    # Place the chosen item. The reward is not needed here: env.step returns it.
    grid_after: UInt8[Tensor, "B H W"]
    kept: Int64[Tensor, "B k-1 2"]
    grid_after, kept, _ = place_items(obs.grid, obs.items, item_index, row, col)

    # Fill the last slot: the arriving item is not known.
    items_after: Int64[Tensor, "B k 2"] = append_item(
        kept, unknown_item(B, kept.device)
    )
    return grid_after, items_after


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
    grids, items, rewards, dones = [], [], [], []

    for _ in range(steps_per_bin):
        # Act, and build the afterstate each bin is about to reach.
        actions: Int64[Tensor, "B 3"] = policy(obs)
        grid_after, items_after = chosen_afterstates(obs, actions)

        # Play the actions. The next observation is read after the reset.
        _, reward, done = env.step(actions)

        # Record the block of B rows.
        grids.append(grid_after.to(storage_device))
        items.append(items_after.to(storage_device))
        rewards.append(reward.to(storage_device))
        dones.append(done.to(storage_device))

        # Restart the bins whose episode just ended.
        obs = env.reset(done)

    return Rollout(
        grid=torch.stack(grids),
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
        grid=rollout.grid[keep],
        items=rollout.items[keep],
        target=kept_target,
    )
