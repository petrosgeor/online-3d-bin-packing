"""Training the value network: rounds of collecting data and fitting to it."""

import torch
from jaxtyping import Float32, Int64
from torch import Tensor

from binpack3d.policy_iteration.collection import ValueDataset
from binpack3d.policy_iteration.value import ValueNetwork


def fit_value(
    network: ValueNetwork,
    optimizer: torch.optim.Optimizer,
    dataset: ValueDataset,
    bin_size: Float32[Tensor, " 3"],
    batch_size: int,
    generator: torch.Generator,
) -> float:
    """Make one pass over ``dataset`` in shuffled minibatches.

    Each minibatch takes one optimizer step on the mean squared error between
    ``V(x)`` and the target. Every sample is used exactly once.

    Args:
        network: the value network to train, updated in place.
        optimizer: the optimizer holding ``network``'s parameters.
        dataset: the ``N`` pairs (afterstate, target) of one round. It may be
            on another device than ``network``; each minibatch is moved.
        bin_size: the bin sides ``(X, Y, Z)`` the afterstates were packed in.
        batch_size: the number of samples per minibatch.
        generator: a CPU random generator for the order of the samples.

    Returns:
        The mean squared error over the ``N`` samples, each measured just
        before the step that used it.

    Raises:
        ValueError: if ``batch_size`` is less than 1 or the dataset is empty.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    N = dataset.target.shape[0]
    if N == 0:
        raise ValueError("the dataset is empty")

    network_device = next(network.parameters()).device
    bin_size = bin_size.to(network_device)
    order: Int64[Tensor, " N"] = torch.randperm(N, generator=generator).to(
        dataset.target.device
    )

    squared_error_sum = torch.zeros((), device=network_device)
    for start in range(0, N, batch_size):
        # Take the next minibatch (M samples, fewer in the last one) and move
        # it to the network's device.
        index: Int64[Tensor, " M"] = order[start : start + batch_size]
        boxes: Float32[Tensor, "M max_items 6"] = dataset.boxes[index].to(
            network_device
        )
        count: Int64[Tensor, " M"] = dataset.count[index].to(network_device)
        items: Float32[Tensor, "M k 3"] = dataset.items[index].to(network_device)
        target: Float32[Tensor, " M"] = dataset.target[index].to(network_device)

        # One step on the minibatch's mean squared error. The error is
        # measured with the network as it is before this step.
        value: Float32[Tensor, " M"] = network(boxes, count, items, bin_size)
        squared_error: Float32[Tensor, " M"] = (value - target) ** 2
        loss = squared_error.mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        squared_error_sum += squared_error.detach().sum()

    return float(squared_error_sum / N)
