import numpy as np
import pytest
import torch

from torch.distributions import Categorical

from fair_corridors.env import OBS_DIM, CorridorEnv, EnvConfig
from fair_corridors.evaluate import evaluate
from fair_corridors.heuristics import make_heuristic
from fair_corridors.ppo import (
    ActorCritic,
    PolicyActor,
    RecurrentActorCritic,
    TrainConfig,
    _collect_rollout,
    compute_gae,
    make_model,
    shape_rewards,
    train,
)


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
    first = train(env_config, config, seed=5).model
    second = train(env_config, config, seed=5).model
    for a, b in zip(first.parameters(), second.parameters()):
        assert torch.equal(a, b)


def test_training_improves_on_the_untrained_policy():
    torch.set_num_threads(1)
    env_config = EnvConfig(num_envs=16, num_aircraft=6)
    history = train(env_config, TrainConfig(iterations=40), seed=1).history
    early = np.mean([h["episode_reward"] for h in history[:5]])
    late = np.mean([h["episode_reward"] for h in history[-5:]])
    assert late > early


def test_recurrent_state_advances_only_for_aircraft_that_act():
    torch.manual_seed(0)
    model = RecurrentActorCritic(hidden_size=8)
    state = torch.randn(3, 2, 8)
    mask = torch.tensor([True, False, True])
    _, _, next_state = model.step(torch.randn(3, OBS_DIM), state, mask)
    assert torch.equal(next_state[1], state[1])
    assert not torch.equal(next_state[0], state[0])


def test_recurrent_policy_depends_on_earlier_observations_and_feed_forward_does_not():
    torch.manual_seed(0)
    recurrent, feed_forward = RecurrentActorCritic(hidden_size=8), ActorCritic(hidden_size=8)
    obs = torch.randn(2, 1, OBS_DIM)
    changed = obs.clone()
    changed[0] += 1.0
    mask = torch.ones(2, 1, dtype=torch.bool)
    first, _ = recurrent.sequence(obs, mask)
    second, _ = recurrent.sequence(changed, mask)
    assert not torch.allclose(first[1], second[1])
    assert torch.equal(feed_forward.actor(obs[1]), feed_forward.actor(changed[1]))


def test_replaying_recurrent_episodes_reproduces_the_rollout():
    # The update replays whole episodes from the initial state; before any gradient step
    # it must give back the log-probabilities and values recorded while acting.
    torch.manual_seed(0)
    config = TrainConfig(recurrent=True, hidden_size=16)
    env = CorridorEnv(EnvConfig(num_envs=3, num_aircraft=5, signal_enabled=True, message_loss=0.5), seed=2)
    model = make_model(config)
    batch = _collect_rollout(env, model, config)
    mask = batch["masks"]
    assert mask.any(axis=0).all()
    with torch.no_grad():
        logits, values = model.sequence(batch["observations"], mask)
    log_probs = Categorical(logits=logits[mask]).log_prob(batch["actions"][mask])
    assert torch.allclose(log_probs, batch["log_probs"][mask], atol=1e-5)
    assert torch.allclose(values[mask], batch["returns"][mask] - batch["advantages"][mask], atol=1e-5)


def test_recurrent_training_is_deterministic_for_a_seed():
    torch.set_num_threads(1)
    env_config = EnvConfig(num_envs=4, num_aircraft=6, signal_enabled=True)
    config = TrainConfig(iterations=2, recurrent=True, hidden_size=16)
    first = train(env_config, config, seed=5).model
    second = train(env_config, config, seed=5).model
    for a, b in zip(first.parameters(), second.parameters()):
        assert torch.equal(a, b)


def test_policy_actor_resets_recurrent_state_between_episodes():
    torch.manual_seed(0)
    actor = PolicyActor(RecurrentActorCritic(hidden_size=8), seed=0, greedy=True)
    config = EnvConfig(num_envs=2, num_aircraft=4, signal_enabled=True)
    assert evaluate(actor, config, seed=1, batches=1) == evaluate(actor, config, seed=1, batches=1)


def agreement_with_teacher(model, teacher, env_config, seed) -> float:
    env = CorridorEnv(env_config, seed)
    actor = PolicyActor(model, seed=0, greedy=True)
    obs, done, agree, total = env.reset(), False, 0, 0
    while not done:
        target, chosen = teacher(env, obs), actor(env, obs)
        agree += int((target == chosen)[env.active].sum())
        total += int(env.active.sum())
        obs, _, _, done = env.step(target)
    return agree / total


@pytest.mark.parametrize("recurrent", [False, True])
def test_imitation_phase_fits_the_teacher(recurrent):
    torch.set_num_threads(1)
    env_config = EnvConfig(num_envs=8, num_aircraft=6, signal_enabled=True)
    config = TrainConfig(iterations=0, recurrent=recurrent, hidden_size=32, imitation_iterations=25,
                         learning_rate=3e-3)
    teacher = make_heuristic("level_priority", 0)
    trained = train(env_config, config, seed=3, teacher=teacher)
    torch.manual_seed(3)
    untrained = make_model(config)
    fitted = agreement_with_teacher(trained.imitation_model, teacher, env_config, seed=7)
    assert fitted > 0.9
    assert fitted > agreement_with_teacher(untrained, teacher, env_config, seed=7) + 0.2


def test_imitation_without_a_teacher_is_refused():
    with pytest.raises(ValueError, match="teacher"):
        train(EnvConfig(num_envs=2, num_aircraft=2), TrainConfig(iterations=0, imitation_iterations=1), seed=0)
