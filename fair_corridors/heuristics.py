"""Centrally sequenced baselines. Unlike the learned policies they read the full state."""

from collections.abc import Callable

import numpy as np

from fair_corridors.env import FAST, HOLD, SLOW, SPEEDS, CorridorEnv


def _sequenced_actions(env: CorridorEnv, priority: np.ndarray) -> np.ndarray:
    """Grant the open gate to the lowest-key branch leader; everyone else keeps separation."""
    separation = env.config.separation
    ahead, _ = env.branch_gaps()
    actions = np.full(ahead.shape, FAST)
    actions[ahead < separation + SPEEDS[FAST]] = SLOW
    actions[ahead < separation + SPEEDS[SLOW]] = HOLD

    ready = env.ready
    actions[ready] = HOLD
    leaders = ready & np.isinf(ahead)
    grant = (env.steps_until_open() == 0) & leaders.any(axis=1)
    envs = np.flatnonzero(grant)
    winners = np.where(leaders, priority, np.inf)[envs].argmin(axis=1)
    actions[envs, winners] = FAST
    return actions


def first_come_first_served(env: CorridorEnv, _obs: np.ndarray) -> np.ndarray:
    return _sequenced_actions(env, env.fix_step.astype(np.float64))


def lowest_battery_first(env: CorridorEnv, _obs: np.ndarray) -> np.ndarray:
    return _sequenced_actions(env, env.battery)


HEURISTICS: dict[str, Callable[[CorridorEnv, np.ndarray], np.ndarray]] = {
    "fcfs": first_come_first_served,
    "priority": lowest_battery_first,
}
