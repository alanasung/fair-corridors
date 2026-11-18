import numpy as np
import pytest
import torch

from fair_corridors.env import EnvConfig
from fair_corridors.ppo import TrainConfig, compute_gae, shape_rewards, train


def standard_gae(rewards, values, gamma, lam):
    advantages, running = [], 0.0
    for t in reversed(range(len(rewards))):
        next_value = values[t + 1] if t + 1 < len(rewards) else 0.0
        running = rewards[t] + gamma * next_value - values[t] + gamma * lam * running
        advantages.append(running)
    return np.array(advantages[::-1])


def test_gae_matches_hand_computed_two_step_episode():
    rewards = np.array([[1.0], [2.0]])
    values = np.array([[0.5], [1.0]])
    decisions = np.ones((2, 1), dtype=bool)
    advantages, returns = compute_gae(rewards, values, decisions, gamma=0.9, gae_lambda=0.8)
    last = 2.0 - 1.0
    first = 1.0 + 0.9 * 1.0 - 0.5 + 0.9 * 0.8 * last
    assert advantages[:, 0] == pytest.approx([first, last])
    assert returns[:, 0] == pytest.approx([first + 0.5, last + 1.0])


def test_gae_matches_reference_recursion_when_every_step_is_a_decision():
    rng = np.random.default_rng(0)
    rewards, values = rng.normal(size=(30, 1)), rng.normal(size=(30, 1))
    advantages, _ = compute_gae(rewards, values, np.ones((30, 1), dtype=bool), 0.99, 0.95)
    assert advantages[:, 0] == pytest.approx(standard_gae(rewards[:, 0], values[:, 0], 0.99, 0.95))


def test_gae_with_lambda_one_gives_discounted_return_minus_value():
    rewards = np.array([[1.0], [1.0], [1.0]])
    values = np.array([[0.2], [0.4], [0.6]])
    advantages, returns = compute_gae(rewards, values, np.ones((3, 1), dtype=bool), 0.5, 1.0)
    assert returns[:, 0] == pytest.approx([1.75, 1.5, 1.0])
    assert advantages[:, 0] == pytest.approx([1.55, 1.1, 0.4])


def test_gae_discounts_rewards_across_a_gap_between_decisions():
    rewards = np.array([[1.0], [2.0], [4.0], [8.0]])
    values = np.array([[0.5], [99.0], [99.0], [3.0]])
    decisions = np.array([[True], [False], [False], [True]])
    gamma, lam = 0.9, 0.8
    advantages, _ = compute_gae(rewards, values, decisions, gamma, lam)

    last = 8.0 - 3.0
    delta = 1.0 + gamma * 2.0 + gamma**2 * 4.0 + gamma**3 * 3.0 - 0.5
    assert advantages[3, 0] == pytest.approx(last)
    assert advantages[0, 0] == pytest.approx(delta + lam * gamma**3 * last)
    assert advantages[1, 0] == 0.0 and advantages[2, 0] == 0.0


def test_gae_folds_rewards_after_the_last_decision_into_it():
    rewards = np.array([[1.0], [2.0], [4.0]])
    values = np.array([[0.0], [0.0], [0.0]])
    decisions = np.array([[True], [False], [False]])
    advantages, _ = compute_gae(rewards, values, decisions, 0.5, 0.9)
    assert advantages[0, 0] == pytest.approx(1.0 + 0.5 * 2.0 + 0.25 * 4.0)


def test_gae_keeps_agents_independent():
    rewards = np.array([[1.0, 5.0], [1.0, 5.0]])
    values = np.zeros((2, 2))
    decisions = np.array([[True, True], [True, False]])
    joint, _ = compute_gae(rewards, values, decisions, 0.9, 0.9)
    alone, _ = compute_gae(rewards[:, :1], values[:, :1], decisions[:, :1], 0.9, 0.9)
    assert joint[:, 0] == pytest.approx(alone[:, 0])


def test_team_reward_gives_every_aircraft_the_mean():
    rewards = np.array([[1.0, 3.0]])
    shaped = shape_rewards(rewards, np.zeros((1, 2)), TrainConfig(team_reward=True))
    assert shaped.tolist() == [[2.0, 2.0]]


def test_fairness_weight_scales_transfers_and_preserves_the_total():
    rewards = np.array([[1.0, 3.0]])
    transfers = np.array([[-0.5, 0.5]])
    shaped = shape_rewards(rewards, transfers, TrainConfig(fairness_weight=2.0))
    assert shaped.tolist() == [[0.0, 4.0]]
    assert shaped.sum() == rewards.sum()


def test_training_is_deterministic_for_a_seed():
    torch.set_num_threads(1)
    env_config = EnvConfig(num_envs=4, num_aircraft=6)
    config = TrainConfig(iterations=2)
    first, _ = train(env_config, config, seed=5)
    second, _ = train(env_config, config, seed=5)
    for a, b in zip(first.parameters(), second.parameters()):
        assert torch.equal(a, b)


def test_training_improves_on_the_untrained_policy():
    torch.set_num_threads(1)
    env_config = EnvConfig(num_envs=16, num_aircraft=6)
    _, history = train(env_config, TrainConfig(iterations=40), seed=1)
    early = np.mean([h["episode_reward"] for h in history[:5]])
    late = np.mean([h["episode_reward"] for h in history[-5:]])
    assert late > early
