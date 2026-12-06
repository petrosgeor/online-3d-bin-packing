"""Training the value network: rounds of collecting data and fitting to it."""

from pathlib import Path

import torch
from jaxtyping import Float32, Int64
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter

from binpack3d.env.candidates import snap_to_lattice
from binpack3d.env.environment import BinPackingEnv, Observation
from binpack3d.evaluation import EvaluationSet, evaluate
from binpack3d.policies import Policy
from binpack3d.policy_iteration.acting import (
    greedy_actions,
    one_step_scores,
    sequential_actions,
)
from binpack3d.policy_iteration.collection import (
    ValueDataset,
    collect_rollout,
    value_dataset,
)
from binpack3d.policy_iteration.placer import PlacerNetwork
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
    placer: PlacerNetwork | None = None,
) -> None:
    """Run rounds of collecting with the greedy policy and fitting the network.

    Each round's data is used in that round only.

    Args:
        network: the value network, updated in place. It must be on ``env``'s
            device and match ``env``'s lookahead and selection window.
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
        writer: receives ``train/loss``, ``train/target_mean``,
            ``train/target_variance`` and (when at least one episode ends)
            ``train/full_list`` every round, plus ``eval/fill`` and
            ``eval/full_list`` on evaluation rounds.
        checkpoint_dir: an existing directory. If given, the network's weights
            are saved here after every ``save_every`` completed rounds, as
            ``network_round_<r>.pt`` and ``network.pt``, so ``network.pt`` is
            always the latest. After the last round ``network.pt`` holds the
            final weights. Only the weights are saved, not the optimizer.
        save_every: how often, in completed rounds, to save the weights when
            ``checkpoint_dir`` is given. Defaults to ``eval_every``, so each
            saved network is one that was also evaluated.
        placer: optional frozen placer network for two-stage sequential acting
            (``sequential_actions``) instead of scoring every ``(item, box)``
            pair jointly. When given, it must be on ``env``'s device and match
            ``env``'s lookahead.

    Raises:
        ValueError: if any count or size is less than 1, or if ``network``
            (or ``placer``) and ``env`` differ in lookahead, selection window
            or device.
    """
    for name, value in (
        ("rounds", rounds),
        ("steps_per_bin", steps_per_bin),
        ("batch_size", batch_size),
        ("eval_every", eval_every),
        ("chunk_size", chunk_size),
    ):
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")
    if save_every is not None and save_every < 1:
        raise ValueError(f"save_every must be at least 1, got {save_every}")
    rounds_per_save = eval_every if save_every is None else save_every
    if network.lookahead != env.lookahead:
        raise ValueError(
            f"network has lookahead {network.lookahead}, env has {env.lookahead}"
        )
    if network.selection_window != env.selection_window:
        raise ValueError(
            f"network has selection_window {network.selection_window}, "
            f"env has {env.selection_window}"
        )
    network_device = next(network.parameters()).device
    if network_device != env.bin_size.device:
        raise ValueError(
            f"network is on device {network_device}, env is on {env.bin_size.device}"
        )
    if placer is not None:
        if placer.lookahead != env.lookahead:
            raise ValueError(
                f"placer has lookahead {placer.lookahead}, env has {env.lookahead}"
            )
        placer_device = next(placer.parameters()).device
        if placer_device != network_device:
            raise ValueError(
                f"placer is on device {placer_device}, network is on {network_device}"
            )

    # Snap eval_set's bin sides onto its own lattice on env's device, matching
    # evaluation_env, so scoring stays exact if eval_set uses another bin size.
    eval_bin_size: Float32[Tensor, " 3"] = snap_to_lattice(
        torch.tensor(eval_set.bin_size, dtype=torch.float32, device=network_device),
        eval_set.tolerance,
    )

    def greedy_policy(bin_size: Float32[Tensor, " 3"]) -> Policy:
        def policy(obs: Observation) -> Int64[Tensor, " B"]:
            # Reads the network as it is now, so it follows every update.
            if placer is not None:
                return sequential_actions(
                    network, placer, obs, env.selection_window, bin_size, chunk_size
                )
            scores = one_step_scores(
                network, obs, env.selection_window, bin_size, chunk_size
            )
            return greedy_actions(scores)

        return policy

    train_policy = greedy_policy(env.bin_size)
    eval_policy = greedy_policy(eval_bin_size)

    def log_evaluation(index: int) -> None:
        result = evaluate(
            eval_set,
            eval_policy,
            env.lookahead,
            env.selection_window,
            network_device,
        )
        writer.add_scalar("eval/fill", float(result.fill.mean()), index)
        writer.add_scalar(
            "eval/full_list", float(result.full_list.float().mean()), index
        )

    for round_index in range(rounds):
        # Evaluate the policy that is about to collect this round's data.
        if round_index % eval_every == 0:
            log_evaluation(round_index)

        # Collect one rollout of steps_per_bin steps per bin.
        rollout = collect_rollout(env, train_policy, steps_per_bin)

        # Value of each bin's last afterstate under the collecting network,
        # computed before the fit changes the weights.
        with torch.no_grad():
            last_value: Float32[Tensor, " B"] = network(
                rollout.boxes[-1].to(network_device),
                rollout.count[-1].to(network_device),
                rollout.items[-1].to(network_device),
                env.bin_size,
            ).to(rollout.reward.device)

        # Targets, then one pass of fitting.
        dataset = value_dataset(rollout, last_value)
        loss = fit_value(
            network, optimizer, dataset, env.bin_size, batch_size, generator
        )

        writer.add_scalar("train/loss", loss, round_index)
        writer.add_scalar(
            "train/target_mean", float(dataset.target.mean()), round_index
        )
        writer.add_scalar(
            "train/target_variance", float(dataset.target.var()), round_index
        )
        if rollout.done.any():
            full_list_share = float(
                (rollout.count[rollout.done] == env.max_items).float().mean()
            )
            writer.add_scalar("train/full_list", full_list_share, round_index)

        # Save the weights after every rounds_per_save completed rounds.
        completed_rounds = round_index + 1
        if checkpoint_dir is not None and completed_rounds % rounds_per_save == 0:
            weights = network.state_dict()
            torch.save(weights, checkpoint_dir / f"network_round_{completed_rounds}.pt")
            torch.save(weights, checkpoint_dir / "network.pt")

    # Evaluate the network produced by the last fit.
    log_evaluation(rounds)

    # Make network.pt the final weights if the last round was not a save round.
    if checkpoint_dir is not None and rounds % rounds_per_save != 0:
        torch.save(network.state_dict(), checkpoint_dir / "network.pt")
