"""Independent PPO with a shared actor and critic, written directly in PyTorch.

Two policy classes share one interface. `ActorCritic` is feed-forward: it acts on the
current observation only. `RecurrentActorCritic` carries a GRU state per aircraft
through the episode, so it can integrate detections and broadcasts over several steps.
Its state advances only on steps where the aircraft acts.

`train` can start from an imitation phase: the policy is first fitted to a teacher
(a hand-designed rule) by supervised learning, and the critic to the teacher's returns,
before PPO continues from there.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from fair_corridors.env import NUM_ACTIONS, OBS_DIM, CorridorEnv, EnvConfig
from fair_corridors.metrics import episode_metrics

Policy = Callable[[CorridorEnv, np.ndarray], np.ndarray]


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
    recurrent: bool = False
    # Batches of teacher rollouts fitted before PPO starts; 0 trains from scratch.
    imitation_iterations: int = 0


def _init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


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
            _init(layer, output_gain if layer is layers[-1] else np.sqrt(2))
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


class _RecurrentHead(nn.Module):
    """Encoder, GRU cell and output layer. The state advances only where `mask` is set."""

    def __init__(self, output_size: int, hidden_size: int, output_gain: float):
        super().__init__()
        self.encoder = _init(nn.Linear(OBS_DIM, hidden_size), np.sqrt(2))
        self.cell = nn.GRUCell(hidden_size, hidden_size)
        self.output = _init(nn.Linear(hidden_size, output_size), output_gain)

    def forward(
        self, obs: torch.Tensor, state: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        updated = self.cell(torch.tanh(self.encoder(obs)), state)
        state = torch.where(mask[:, None], updated, state)
        return self.output(state), state


class RecurrentActorCritic(nn.Module):
    """Separate GRU actor and critic; the state holds both, shape (batch, 2, hidden)."""

    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.hidden_size = hidden_size
        self.actor = _RecurrentHead(NUM_ACTIONS, hidden_size, output_gain=0.01)
        self.critic = _RecurrentHead(1, hidden_size, output_gain=1.0)

    def initial_state(self, batch: int) -> torch.Tensor:
        return torch.zeros(batch, 2, self.hidden_size)

    def step(
        self, obs: torch.Tensor, state: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One step for a flat batch of aircraft: logits, values and the next state."""
        logits, actor_state = self.actor(obs, state[:, 0], mask)
        values, critic_state = self.critic(obs, state[:, 1], mask)
        return logits, values.squeeze(-1), torch.stack([actor_state, critic_state], dim=1)

    def sequence(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits (T, B, actions) and values (T, B) for whole episodes from the initial state."""
        state = self.initial_state(obs.shape[1])
        logits, values = [], []
        for t in range(obs.shape[0]):
            step_logits, step_values, state = self.step(obs[t], state, mask[t])
            logits.append(step_logits)
            values.append(step_values)
        return torch.stack(logits), torch.stack(values)


def make_model(config: TrainConfig) -> nn.Module:
    return RecurrentActorCritic(config.hidden_size) if config.recurrent else ActorCritic(config.hidden_size)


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
    """Acts for the aircraft currently able to act: samples, or takes the most likely action.

    A recurrent policy keeps one actor state per aircraft, reset whenever the
    environment is at step 0.
    """

    def __init__(self, model: nn.Module, seed: int, greedy: bool = False):
        self.model = model
        self.greedy = greedy
        self.generator = torch.Generator().manual_seed(seed)
        self.state: torch.Tensor | None = None

    def _logits(self, env: CorridorEnv, obs: np.ndarray, mask: np.ndarray) -> torch.Tensor | None:
        if isinstance(self.model, RecurrentActorCritic):
            flat_mask = torch.from_numpy(mask.reshape(-1))
            if env.t == 0 or self.state is None:
                self.state = self.model.initial_state(mask.size)[:, 0]
            logits, self.state = self.model.actor(
                torch.from_numpy(obs.reshape(mask.size, -1)), self.state, flat_mask
            )
            return logits[flat_mask] if mask.any() else None
        return self.model.actor(torch.from_numpy(obs[mask])) if mask.any() else None

    @torch.no_grad()
    def __call__(self, env: CorridorEnv, obs: np.ndarray) -> np.ndarray:
        actions = np.zeros(obs.shape[:2], dtype=np.int64)
        mask = env.active
        logits = self._logits(env, obs, mask)
        if logits is not None:
            if self.greedy:
                chosen = logits.argmax(dim=-1)
            else:
                chosen = torch.multinomial(logits.softmax(dim=-1), 1, generator=self.generator).squeeze(-1)
            actions[mask] = chosen.numpy()
        return actions


def _collect_rollout(
    env: CorridorEnv, model: nn.Module, config: TrainConfig, teacher: Policy | None = None
) -> dict:
    """Run one batch of whole episodes with the policy, or with `teacher` choosing the actions.

    Feed-forward batches hold only decision steps, flattened. Recurrent batches keep the
    (time, aircraft) layout, with a mask of decision steps, so episodes can be replayed.
    """
    c = env.config
    shape = (c.horizon, c.num_envs, c.num_aircraft)
    recurrent = isinstance(model, RecurrentActorCritic)
    observations = np.zeros((*shape, OBS_DIM), dtype=np.float32)
    actions = np.zeros(shape, dtype=np.int64)
    log_probs = np.zeros(shape, dtype=np.float32)
    values = np.zeros(shape, dtype=np.float32)
    rewards = np.zeros(shape, dtype=np.float32)
    decisions = np.zeros(shape, dtype=bool)

    obs = env.reset()
    state = model.initial_state(c.num_envs * c.num_aircraft) if recurrent else None
    for t in range(c.horizon):
        mask = env.active
        step_actions = teacher(env, obs) if teacher is not None else np.zeros(shape[1:], dtype=np.int64)
        if teacher is None and (recurrent or mask.any()):
            with torch.no_grad():
                if recurrent:
                    flat_mask = torch.from_numpy(mask.reshape(-1))
                    flat_obs = torch.from_numpy(obs.reshape(-1, OBS_DIM))
                    logits, step_values, state = model.step(flat_obs, state, flat_mask)
                    logits, step_values = logits[flat_mask], step_values[flat_mask]
                else:
                    obs_tensor = torch.from_numpy(obs[mask])
                    logits, step_values = model.actor(obs_tensor), model.value(obs_tensor)
                if mask.any():
                    dist = Categorical(logits=logits)
                    sampled = dist.sample()
                    log_probs[t][mask] = dist.log_prob(sampled).numpy()
                    values[t][mask] = step_values.numpy()
                    step_actions[mask] = sampled.numpy()
        observations[t] = obs
        actions[t] = step_actions
        decisions[t] = mask
        obs, base_rewards, transfers, _ = env.step(step_actions)
        rewards[t] = shape_rewards(base_rewards, transfers, config)

    # A teacher batch fits the critic to discounted returns: GAE with zero values and lambda 1.
    lam = 1.0 if teacher is not None else config.gae_lambda
    advantages, returns = compute_gae(rewards, values, decisions, config.gamma, lam)
    batch = {"mean_episode_reward": float(rewards.sum(axis=0).mean())}
    arrays = {
        "observations": observations,
        "actions": actions,
        "log_probs": log_probs,
        "advantages": advantages,
        "returns": returns,
    }
    if recurrent:
        steps = c.horizon
        batch["masks"] = torch.from_numpy(decisions.reshape(steps, -1))
        for key, value in arrays.items():
            batch[key] = torch.from_numpy(value.reshape(steps, decisions[0].size, *value.shape[3:]))
    else:
        for key, value in arrays.items():
            batch[key] = torch.from_numpy(value[decisions])
    return batch


def _minibatches(model: nn.Module, batch: dict, config: TrainConfig):
    """Yield (distribution, values, targets) for each minibatch of every epoch.

    Feed-forward minibatches are random decision steps; recurrent minibatches are random
    aircraft whose whole episodes are replayed from the initial state.
    """
    recurrent = "masks" in batch
    size = batch["observations"].shape[1] if recurrent else len(batch["observations"])
    minibatch_size = size // config.minibatches
    targets = ("actions", "log_probs", "advantages", "returns")
    for _ in range(config.update_epochs):
        # Drop the remainder: a tiny trailing minibatch makes advantage normalization unstable.
        for indices in torch.randperm(size).split(minibatch_size)[: config.minibatches]:
            if recurrent:
                mask = batch["masks"][:, indices]
                logits, values = model.sequence(batch["observations"][:, indices], mask)
                yield (
                    Categorical(logits=logits[mask]),
                    values[mask],
                    {key: batch[key][:, indices][mask] for key in targets},
                )
            else:
                obs = batch["observations"][indices]
                yield (
                    model.distribution(obs),
                    model.value(obs),
                    {key: batch[key][indices] for key in targets},
                )


def _apply(model: nn.Module, optimizer: torch.optim.Optimizer, loss: torch.Tensor, config: TrainConfig) -> None:
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
    optimizer.step()


def _update(model: nn.Module, optimizer: torch.optim.Optimizer, batch: dict, config: TrainConfig) -> None:
    for dist, values, target in _minibatches(model, batch, config):
        log_ratio = dist.log_prob(target["actions"]) - target["log_probs"]
        adv = target["advantages"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ratio = log_ratio.exp()
        clipped_ratio = ratio.clamp(1 - config.clip_range, 1 + config.clip_range)
        policy_loss = -torch.minimum(adv * ratio, adv * clipped_ratio).mean()
        value_loss = (values - target["returns"]).pow(2).mean()
        loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * dist.entropy().mean()
        _apply(model, optimizer, loss, config)


def _imitate(model: nn.Module, optimizer: torch.optim.Optimizer, batch: dict, config: TrainConfig) -> None:
    """Fit the actor to the teacher's actions and the critic to its discounted returns."""
    for dist, values, target in _minibatches(model, batch, config):
        imitation_loss = -dist.log_prob(target["actions"]).mean()
        value_loss = (values - target["returns"]).pow(2).mean()
        _apply(model, optimizer, imitation_loss + config.value_coef * value_loss, config)


@dataclass
class Trained:
    model: nn.Module
    history: list[dict[str, float]]
    # The policy after the imitation phase, before any PPO update; None without a teacher.
    imitation_model: nn.Module | None = None


def train(env_config: EnvConfig, config: TrainConfig, seed: int, teacher: Policy | None = None) -> Trained:
    """Train one policy; returns it with a per-iteration learning curve."""
    torch.manual_seed(seed)
    env = CorridorEnv(env_config, seed)
    model = make_model(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)

    imitation_model = None
    if config.imitation_iterations:
        if teacher is None:
            raise ValueError("an imitation phase needs a teacher")
        for _ in range(config.imitation_iterations):
            _imitate(model, optimizer, _collect_rollout(env, model, config, teacher), config)
        imitation_model = make_model(config)
        imitation_model.load_state_dict(model.state_dict())

    history = []
    for iteration in range(config.iterations):
        remaining = 1.0 - iteration / config.iterations
        optimizer.param_groups[0]["lr"] = config.learning_rate * remaining
        batch = _collect_rollout(env, model, config)
        history.append(
            {"iteration": iteration, "episode_reward": batch["mean_episode_reward"], **episode_metrics(env)}
        )
        _update(model, optimizer, batch, config)
    return Trained(model, history, imitation_model)
