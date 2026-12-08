"""Hand-designed baselines.

Central baselines read the full state and send one clearance per open gate over a
link that can be down; without a clearance an aircraft holds at its gate.
Decentralized baselines decide from what each aircraft senses and hears on the
current step, so they degrade with missed detections and lost broadcasts, and they
never use the central link.

Every baseline flies the same way away from the gate: full speed unless closing on
the aircraft ahead, and hold once ready unless the rule says to go.
"""

from collections.abc import Callable

import numpy as np

from fair_corridors.env import FAST, HOLD, SLOW, SPEEDS, CorridorEnv
from fair_corridors.fairness import delay_levels

Policy = Callable[[CorridorEnv, np.ndarray], np.ndarray]


def approach_actions(env: CorridorEnv) -> np.ndarray:
    """Close up on the gate while keeping in-trail separation; ready aircraft hold."""
    separation = env.config.separation
    ahead, _ = env.branch_gaps()
    actions = np.full(ahead.shape, FAST)
    actions[ahead < separation + SPEEDS[FAST]] = SLOW
    actions[ahead < separation + SPEEDS[SLOW]] = HOLD
    actions[env.ready] = HOLD
    return actions


def central_clearances(env: CorridorEnv, priority: np.ndarray) -> np.ndarray:
    """Clear the lowest-key segment leader at every open gate, where the link is up."""
    ahead, _ = env.branch_gaps()
    leaders = env.ready & np.isinf(ahead) & (env.steps_until_open() == 0)
    cleared = np.zeros(leaders.shape, dtype=bool)
    for gate in range(env.config.layout.num_gates):
        candidates = leaders & (env.gate == gate) & env.link_up[:, None]
        envs = np.flatnonzero(candidates.any(axis=1))
        winners = np.where(candidates, priority, np.inf)[envs].argmin(axis=1)
        cleared[envs, winners] = True
    return cleared


def approach_priority_push(env: CorridorEnv) -> np.ndarray:
    """Go unless a sensed contender comes from an approach with right of way. No messages."""
    blocked = (env.sensed_contenders() & env.has_priority()).any(axis=2)
    return env.ready & (env.steps_until_open() == 0) & ~blocked


def level_priority_push(env: CorridorEnv) -> np.ndarray:
    """Most delayed goes first, by broadcast delay level; ties go to the approach with right of way.

    A contender that is sensed but not heard is treated by approach priority alone.
    """
    c = env.config
    levels = delay_levels(env.current_delays(), c.delay_bin, c.num_levels)
    heard = env.heard_contenders()
    theirs, mine = levels[:, None, :], levels[:, :, None]
    priority = env.has_priority()
    outranked = heard & ((theirs > mine) | ((theirs == mine) & priority))
    unheard = env.sensed_contenders() & ~heard & priority
    return env.ready & (env.steps_until_open() == 0) & ~(outranked | unheard).any(axis=2)


class FirstComeFirstServed:
    """Central sequencing by time of arrival at the gate. Holds when the link is down."""

    def __init__(self, fallback: Callable[[CorridorEnv], np.ndarray] | None = None):
        self.fallback = fallback

    def __call__(self, env: CorridorEnv, _obs: np.ndarray) -> np.ndarray:
        actions = approach_actions(env)
        actions[central_clearances(env, env.fix_step.astype(np.float64))] = FAST
        if self.fallback is not None:
            local = self.fallback(env) & ~env.link_up[:, None]
            actions[local] = FAST
        return actions


class RandomAccess:
    """Slotted-ALOHA style: with k sensed contenders, go with probability 1/(k+1). No messages."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def __call__(self, env: CorridorEnv, _obs: np.ndarray) -> np.ndarray:
        actions = approach_actions(env)
        contenders = env.sensed_contenders().sum(axis=2)
        draw = self.rng.random(contenders.shape)
        go = env.ready & (env.steps_until_open() == 0) & (draw < 1.0 / (contenders + 1))
        actions[go] = FAST
        return actions


class LocalRule:
    def __init__(self, push: Callable[[CorridorEnv], np.ndarray]):
        self.push = push

    def __call__(self, env: CorridorEnv, _obs: np.ndarray) -> np.ndarray:
        actions = approach_actions(env)
        actions[self.push(env)] = FAST
        return actions


CENTRAL = ("fcfs", "fcfs_fallback")
DECENTRALIZED = ("random_access", "approach_priority", "level_priority")
HEURISTICS = (*CENTRAL, *DECENTRALIZED)


def make_heuristic(name: str, seed: int) -> Policy:
    if name == "fcfs":
        return FirstComeFirstServed()
    if name == "fcfs_fallback":
        return FirstComeFirstServed(fallback=level_priority_push)
    if name == "random_access":
        return RandomAccess(seed)
    if name == "approach_priority":
        return LocalRule(approach_priority_push)
    if name == "level_priority":
        return LocalRule(level_priority_push)
    raise ValueError(f"unknown heuristic {name!r}")
