import torch
from helpers2d import first_valid_actions, random_valid_actions

from binpack2d.env.environment import BinPackingEnv, Observation
from binpack2d.env.generators import UniformGenerator
from binpack2d.evaluation import EvaluationSet, evaluate, evaluation_env


def small_set() -> EvaluationSet:
    return EvaluationSet(
        height=6, width=6, generator=UniformGenerator(), num_bins=5, episodes_per_bin=3
    )


def test_evaluate_returns_one_fill_per_episode(device):
    eval_set = small_set()
    fills = evaluate(eval_set, first_valid_actions, lookahead=3, device=device)
    assert fills.shape == (eval_set.num_episodes,) == (15,)
    assert fills.device.type == "cpu"
    assert ((fills > 0) & (fills <= 1)).all()


def test_evaluate_is_deterministic_for_a_deterministic_policy():
    eval_set = small_set()
    first = evaluate(eval_set, first_valid_actions, lookahead=3, selection_window=2)
    second = evaluate(eval_set, first_valid_actions, lookahead=3, selection_window=2)
    assert torch.equal(first, second)


def test_evaluate_matches_playing_each_sequence_alone():
    """Entry j * num_bins + b is bin b's episode j, played to its end."""
    eval_set = small_set()
    fills = evaluate(eval_set, first_valid_actions, lookahead=2)
    for j in range(eval_set.episodes_per_bin):
        for b in range(eval_set.num_bins):
            env = evaluation_env(eval_set, lookahead=2)
            only_b = torch.zeros(eval_set.num_bins, dtype=torch.bool)
            only_b[b] = True
            obs = env.reset(only_b)  # bin b's episode 0
            for _ in range(j):  # advance bin b to its episode j
                obs = env.reset(only_b)
            bins_indices = torch.tensor([b])
            while not env.done[b]:
                actions = first_valid_actions(obs.subset(bins_indices))
                obs, _, _ = env.step(actions, bins_indices)
            assert fills[j * eval_set.num_bins + b] == env.fill_ratio[b]


def test_evaluation_env_is_new_and_uses_the_set():
    eval_set = small_set()
    env = evaluation_env(eval_set, lookahead=3)
    assert isinstance(env, BinPackingEnv)
    assert (env.batch_size, env.seed) == (5, eval_set.seed)
    assert env is not evaluation_env(eval_set, lookahead=3)


def test_evaluate_shows_the_policy_only_playing_bins():
    seen = []

    def policy(obs: Observation) -> torch.Tensor:
        assert obs.mask.flatten(start_dim=1).any(dim=1).all()  # no done bin
        seen.append(obs.grid.shape[0])
        return random_valid_actions(obs.mask, torch.Generator().manual_seed(len(seen)))

    evaluate(small_set(), policy, lookahead=3)
    assert max(seen) == 5 and min(seen) < 5
