"""Independent PPO with a shared actor and critic, written directly in PyTorch."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from fair_corridors.env import NUM_ACTIONS, OBS_DIM, CorridorEnv, EnvConfig
from fair_corridors.metrics import episode_metrics


@dataclass(frozen=True)
class TrainConfig:
    iterations: int = 150
    fairness_weight: float = 0.0
    team_reward: bool = False
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatches: int = 4
    hidden_size: int = 64


def _mlp(output_size: int, hidden_size: int, output_gain: float) -> nn.Sequential:
    layers = [
        nn.Linear(OBS_DIM, hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size, hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size, output_size),
    ]
    for layer in layers:
        if isinstance(layer, nn.Linear):
            gain = output_gain if layer is layers[-1] else np.sqrt(2)
            nn.init.orthogonal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, hidden_size: int = 64):
        super().__init__()
        # A small final gain starts the policy near uniform, which PPO needs for exploration.
        self.actor = _mlp(NUM_ACTIONS, hidden_size, output_gain=0.01)
        self.critic = _mlp(1, hidden_size, output_gain=1.0)

    def distribution(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.actor(obs))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    decisions: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized advantage estimation over complete episodes, for time-first arrays.

    An aircraft does not act on every step: it may be flying a go-around, or it may
    have left the system. Rewards on those steps are discounted back onto its previous
    decision, which makes this GAE on the semi-Markov process of decisions. With every
    step a decision it reduces to the standard recursion. Episodes end at the array
    boundary, so nothing is bootstrapped past the final step.
    """
    advantages = np.zeros_like(rewards)
    next_value = np.zeros_like(rewards[0])
    next_advantage = np.zeros_like(rewards[0])
    carried_reward = np.zeros_like(rewards[0])
    gap_discount = np.ones_like(rewards[0])

    for t in reversed(range(len(rewards))):
        decided = decisions[t]
        reward_to_next = rewards[t] + gamma * carried_reward
        delta = reward_to_next + gamma * gap_discount * next_value - values[t]
        advantage = delta + gamma * gae_lambda * gap_discount * next_advantage

        advantages[t] = np.where(decided, advantage, 0.0)
        next_value = np.where(decided, values[t], next_value)
        next_advantage = np.where(decided, advantage, next_advantage)
        carried_reward = np.where(decided, 0.0, reward_to_next)
        gap_discount = np.where(decided, 1.0, gamma * gap_discount)

    returns = np.where(decisions, advantages + values, 0.0)
    return advantages, returns


def shape_rewards(
    rewards: np.ndarray, transfers: np.ndarray, config: TrainConfig
) -> np.ndarray:
    if config.team_reward:
        return np.broadcast_to(rewards.mean(axis=1, keepdims=True), rewards.shape).copy()
    return rewards + config.fairness_weight * transfers


class PolicyActor:
    """Acts for the aircraft currently able to act: samples, or takes the most likely action."""

    def __init__(self, model: ActorCritic, seed: int, greedy: bool = False):
        self.model = model
        self.greedy = greedy
        self.generator = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def __call__(self, env: CorridorEnv, obs: np.ndarray) -> np.ndarray:
        actions = np.zeros(obs.shape[:2], dtype=np.int64)
        mask = env.active
        if mask.any():
            logits = self.model.actor(torch.from_numpy(obs[mask]))
            if self.greedy:
                chosen = logits.argmax(dim=-1)
            else:
                chosen = torch.multinomial(logits.softmax(dim=-1), 1, generator=self.generator).squeeze(-1)
            actions[mask] = chosen.numpy()
        return actions


def _collect_rollout(
    env: CorridorEnv, model: ActorCritic, config: TrainConfig
) -> dict[str, np.ndarray]:
    c = env.config
    shape = (c.horizon, c.num_envs, c.num_aircraft)
    observations = np.zeros((*shape, OBS_DIM), dtype=np.float32)
    actions = np.zeros(shape, dtype=np.int64)
    log_probs = np.zeros(shape, dtype=np.float32)
    values = np.zeros(shape, dtype=np.float32)
    rewards = np.zeros(shape, dtype=np.float32)
    decisions = np.zeros(shape, dtype=bool)

    obs = env.reset()
    for t in range(c.horizon):
        mask = env.active
        step_actions = np.zeros(shape[1:], dtype=np.int64)
        if mask.any():
            with torch.no_grad():
                obs_tensor = torch.from_numpy(obs[mask])
                dist = model.distribution(obs_tensor)
                sampled = dist.sample()
                log_probs[t][mask] = dist.log_prob(sampled).numpy()
                values[t][mask] = model.value(obs_tensor).numpy()
            step_actions[mask] = sampled.numpy()
        observations[t] = obs
        actions[t] = step_actions
        decisions[t] = mask
        obs, base_rewards, transfers, _ = env.step(step_actions)
        rewards[t] = shape_rewards(base_rewards, transfers, config)

    advantages, returns = compute_gae(rewards, values, decisions, config.gamma, config.gae_lambda)
    return {
        "observations": observations[decisions],
        "actions": actions[decisions],
        "log_probs": log_probs[decisions],
        "advantages": advantages[decisions],
        "returns": returns[decisions],
        "mean_episode_reward": float(rewards.sum(axis=0).mean()),
    }


def _update(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, np.ndarray],
    config: TrainConfig,
) -> None:
    observations = torch.from_numpy(batch["observations"])
    actions = torch.from_numpy(batch["actions"])
    old_log_probs = torch.from_numpy(batch["log_probs"])
    advantages = torch.from_numpy(batch["advantages"])
    returns = torch.from_numpy(batch["returns"])

    size = len(observations)
    minibatch_size = size // config.minibatches
    for _ in range(config.update_epochs):
        # Drop the remainder: a tiny trailing minibatch makes advantage normalization unstable.
        for indices in torch.randperm(size).split(minibatch_size)[: config.minibatches]:
            dist = model.distribution(observations[indices])
            log_ratio = dist.log_prob(actions[indices]) - old_log_probs[indices]
            adv = advantages[indices]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            ratio = log_ratio.exp()
            clipped_ratio = ratio.clamp(1 - config.clip_range, 1 + config.clip_range)
            policy_loss = -torch.minimum(adv * ratio, adv * clipped_ratio).mean()
            value_loss = (model.value(observations[indices]) - returns[indices]).pow(2).mean()
            loss = (
                policy_loss
                + config.value_coef * value_loss
                - config.entropy_coef * dist.entropy().mean()
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()


def train(
    env_config: EnvConfig, config: TrainConfig, seed: int
) -> tuple[ActorCritic, list[dict[str, float]]]:
    """Train one policy; returns it with a per-iteration learning curve."""
    torch.manual_seed(seed)
    env = CorridorEnv(env_config, seed)
    model = ActorCritic(config.hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)

    history = []
    for iteration in range(config.iterations):
        remaining = 1.0 - iteration / config.iterations
        optimizer.param_groups[0]["lr"] = config.learning_rate * remaining
        batch = _collect_rollout(env, model, config)
        history.append(
            {"iteration": iteration, "episode_reward": batch["mean_episode_reward"], **episode_metrics(env)}
        )
        _update(model, optimizer, batch, config)
    return model, history
