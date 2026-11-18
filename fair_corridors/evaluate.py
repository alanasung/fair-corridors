"""Run any policy on held-out episodes."""

from collections.abc import Callable

import numpy as np

from fair_corridors.env import CorridorEnv, EnvConfig
from fair_corridors.metrics import METRIC_NAMES, episode_metrics

Policy = Callable[[CorridorEnv, np.ndarray], np.ndarray]


def evaluate(policy: Policy, env_config: EnvConfig, seed: int, batches: int) -> dict[str, float]:
    """Mean metrics over `batches` batches of episodes.

    The environment seed fixes the traffic scenarios, so every method evaluated with
    the same seed faces identical arrivals, branches and batteries.
    """
    env = CorridorEnv(env_config, seed)
    totals = dict.fromkeys(METRIC_NAMES, 0.0)
    for _ in range(batches):
        obs = env.reset()
        done = False
        while not done:
            obs, _, _, done = env.step(policy(env, obs))
        for name, value in episode_metrics(env).items():
            totals[name] += value / batches
    return totals
