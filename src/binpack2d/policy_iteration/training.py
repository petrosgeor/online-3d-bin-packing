"""Training the value network: rounds of collecting data and fitting to it."""

from pathlib import Path

import torch
from jaxtyping import Float32, Int64
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter

from binpack2d.env.environment import BinPackingEnv, Observation
from binpack2d.evaluation import EvaluationSet, evaluate
from binpack2d.policy_iteration.acting import greedy_actions, one_step_scores
from binpack2d.policy_iteration.collection import (
    ValueDataset,
    collect_rollout,
    value_dataset,
)
from binpack2d.policy_iteration.value import ValueNetwork


def fit_value(
    network: ValueNetwork,
    optimizer: torch.optim.Optimizer,
    dataset: ValueDataset,
    batch_size: int,
    generator: torch.Generator,
) -> float:
    """Make one pass over ``dataset`` in shuffled minibatches.

    Args:
        network: the value network to train, updated in place.
        optimizer: the optimizer holding ``network``'s parameters.
        dataset: the ``N`` pairs (afterstate, target) of one round.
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
    order: Int64[Tensor, " N"] = torch.randperm(N, generator=generator).to(
        dataset.target.device
    )

    squared_error_sum = torch.zeros((), device=network_device)
    for start in range(0, N, batch_size):
        # Take the next minibatch and move it to the network's device.
        index: Int64[Tensor, " M"] = order[start : start + batch_size]
        grid = dataset.grid[index].to(network_device)
        items = dataset.items[index].to(network_device)
        target: Float32[Tensor, " M"] = dataset.target[index].to(network_device)

        # One step on the minibatch's mean squared error.
        value: Float32[Tensor, " M"] = network.forward(grid, items)
        squared_error: Float32[Tensor, " M"] = (value - target) ** 2
        loss = squared_error.mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        squared_error_sum += squared_error.detach().sum()

    return float(squared_error_sum / N)


def train(
    network: ValueNetwork,
    optimizer: torch.optim.Optimizer,
    env: BinPackingEnv,
    eval_set: EvaluationSet,
    rounds: int,
    steps_per_bin: int,
    batch_size: int,
    eval_every: int,
    chunk_size: int,
    generator: torch.Generator,
    writer: SummaryWriter,
    checkpoint_dir: Path | None = None,
    save_every: int | None = None,
) -> None:
    """Run rounds of collecting with the greedy policy and fitting the network.

    Each round's data is used in that round only.

    Args:
        network: the value network, updated in place. It must be on ``env``'s
            device and have ``env``'s lookahead.
        optimizer: the optimizer holding ``network``'s parameters.
        env: the training environment.
        eval_set: the fixed item sequences the policy is evaluated on.
        rounds: the number of rounds.
        steps_per_bin: the number of steps each bin plays per round.
        batch_size: the number of samples per minibatch.
        eval_every: evaluate at the start of every round whose index is a
            multiple of this, starting with round 0. The final network is
            always evaluated after the last round, at index ``rounds``.
        chunk_size: the number of afterstates the network scores in one call
            when acting. Peak GPU memory grows with it.
        generator: a CPU random generator for the order of the samples.
        writer: receives ``train/loss``, ``train/target_mean`` and
            ``train/target_variance`` every round, and ``eval/fill`` on
            evaluation rounds.
        checkpoint_dir: if given, save weights here every ``save_every``
            completed rounds as ``network_round_<r>.pt`` and ``network.pt``
            (always the latest), plus ``network.pt`` after the final round.
        save_every: how often (in completed rounds) to save weights when
            ``checkpoint_dir`` is given. Defaults to ``eval_every``.

    Raises:
        ValueError: if ``rounds``, ``eval_every``, ``chunk_size`` or
            ``save_every`` is less than 1, or if ``network`` and ``env``
            differ in lookahead.
    """
    if rounds < 1:
        raise ValueError(f"rounds must be at least 1, got {rounds}")
    if eval_every < 1:
        raise ValueError(f"eval_every must be at least 1, got {eval_every}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")
    if save_every is not None and save_every < 1:
        raise ValueError(f"save_every must be at least 1, got {save_every}")
    if network.lookahead != env.lookahead:
        raise ValueError(
            f"network has lookahead {network.lookahead}, env has {env.lookahead}"
        )
    effective_save_every = eval_every if save_every is None else save_every
    network_device = next(network.parameters()).device

    def policy(obs: Observation) -> Int64[Tensor, "B 3"]:
        # Reads the network as it is now, so it follows every update.
        return greedy_actions(one_step_scores(network, obs, chunk_size))

    def log_evaluation(index: int) -> None:
        fills: Float32[Tensor, " n"] = evaluate(
            eval_set, policy, env.lookahead, env.selection_window, env.device
        )
        writer.add_scalar("eval/fill", float(fills.mean()), index)

    for round_index in range(rounds):
        # Evaluate the policy that is about to collect this round's data.
        if round_index % eval_every == 0:
            log_evaluation(round_index)

        # Collect.
        rollout = collect_rollout(env, policy, steps_per_bin)

        # Value of each bin's last afterstate, from the network that
        # collected the rollout: computed before the fit changes it.
        with torch.no_grad():
            last_value: Float32[Tensor, " B"] = network.forward(
                rollout.grid[-1].to(network_device),
                rollout.items[-1].to(network_device),
            ).to(rollout.reward.device)

        # Targets, then one pass of fitting.
        dataset = value_dataset(rollout, last_value)
        loss = fit_value(network, optimizer, dataset, batch_size, generator)

        writer.add_scalar("train/loss", loss, round_index)
        writer.add_scalar(
            "train/target_mean", float(dataset.target.mean()), round_index
        )
        writer.add_scalar(
            "train/target_variance", float(dataset.target.var()), round_index
        )

        completed_rounds = round_index + 1
        if checkpoint_dir is not None and completed_rounds % effective_save_every == 0:
            state = network.state_dict()
            torch.save(state, checkpoint_dir / f"network_round_{completed_rounds}.pt")
            torch.save(state, checkpoint_dir / "network.pt")

    # Evaluate the network produced by the last fit.
    log_evaluation(rounds)
    if checkpoint_dir is not None and rounds % effective_save_every != 0:
        torch.save(network.state_dict(), checkpoint_dir / "network.pt")
