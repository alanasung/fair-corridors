"""Vectorized merge-access environment for a shared air corridor.

Aircraft fly inbound along radial branches toward one merge point. Entering the
corridor needs a free gate: a minimum headway since the last entry and a free
corridor slot. Simultaneous or early entries force a go-around, so pushing pays
only when others yield. Hovering drains the battery, so an aircraft that keeps
yielding eventually has to divert.

All state arrays are (num_envs, num_aircraft). Every environment in a batch shares
one clock, so a batch runs whole episodes and resets together.
"""

import math
from dataclasses import dataclass

import numpy as np

from fair_corridors.fairness import delay_levels, merge_payments, settle

HOLD, SLOW, FAST = 0, 1, 2
NUM_ACTIONS = 3
SPEEDS = np.array([0.0, 0.5, 1.0])
# Hover is the most power-hungry regime for an eVTOL; slow cruise is the most efficient.
BURN_RATES = np.array([1.3, 0.8, 1.0])

PENDING, ACTIVE, MERGED, DIVERTED = 0, 1, 2, 3

OBS_DIM = 15
SIGNAL_OBS = slice(10, 15)

_NEVER = 1 << 30


@dataclass(frozen=True)
class EnvConfig:
    num_envs: int = 32
    num_aircraft: int = 12
    demand: float = 1.0  # arrival rate as a fraction of corridor capacity
    signal_enabled: bool = False
    transfer_rule: str = "neighbours"

    branch_lengths: tuple[float, ...] = (6.0, 9.0, 12.0)
    branch_weights: tuple[float, ...] = (0.5, 0.3, 0.2)
    headway: int = 3
    corridor_capacity: int = 3
    corridor_transit: int = 12
    separation: float = 1.0
    go_around_steps: int = 4
    sensing_radius: float = 4.0
    comm_radius: float = 5.0
    battery_range: tuple[float, float] = (30.0, 50.0)
    delay_bin: int = 4
    num_levels: int = 8
    horizon_margin: int = 6

    merge_reward: float = 1.0
    delay_cost: float = 0.02
    conflict_penalty: float = 0.5
    separation_penalty: float = 0.1
    diversion_penalty: float = 2.0

    @property
    def capacity_rate(self) -> float:
        return min(1.0 / self.headway, self.corridor_capacity / self.corridor_transit)

    @property
    def arrival_window(self) -> int:
        return math.ceil(self.num_aircraft / (self.demand * self.capacity_rate))

    @property
    def horizon(self) -> int:
        longest = math.ceil(max(self.branch_lengths) / SPEEDS[FAST])
        return self.arrival_window + longest + self.horizon_margin


class CorridorEnv:
    def __init__(self, config: EnvConfig, seed: int):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.lengths = np.asarray(config.branch_lengths)
        angles = 2 * np.pi * np.arange(len(self.lengths)) / len(self.lengths)
        self.branch_dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        self.reset()

    def reset(self) -> np.ndarray:
        c = self.config
        shape = (c.num_envs, c.num_aircraft)
        self.t = 0
        self.scheduled = np.sort(self.rng.integers(0, c.arrival_window, shape), axis=1)
        self.branch = self.rng.choice(len(self.lengths), shape, p=c.branch_weights)
        self.battery = self.rng.uniform(*c.battery_range, shape)
        self.x = self.lengths[self.branch].copy()
        self.free_flow = np.ceil(self.lengths[self.branch] / SPEEDS[FAST]).astype(np.int64)
        self.status = np.full(shape, PENDING)
        self.airborne = np.zeros(shape, dtype=bool)
        self.ready_step = self.scheduled.copy()
        self.fix_step = np.full(shape, _NEVER)
        self.entry_step = np.full(shape, -_NEVER)
        self.merge_step = np.full(shape, _NEVER)
        self.next_headway_step = np.zeros(c.num_envs, dtype=np.int64)
        self.same_branch = self.branch[:, None, :] == self.branch[:, :, None]
        self.same_branch &= ~np.eye(c.num_aircraft, dtype=bool)[None]
        self.in_trail_prev = np.zeros((c.num_envs, c.num_aircraft, c.num_aircraft), dtype=bool)
        self.gate_conflicts = np.zeros(c.num_envs, dtype=np.int64)
        self.in_trail_events = np.zeros(c.num_envs, dtype=np.int64)
        self._activate_due()
        return self.observe()

    @property
    def active(self) -> np.ndarray:
        return self.status == ACTIVE

    @property
    def ready(self) -> np.ndarray:
        """Aircraft close enough to enter the corridor on their next fast move."""
        return self.active & (self.x <= SPEEDS[FAST])

    def corridor_occupancy(self) -> np.ndarray:
        inside = (self.status == MERGED) & (self.t < self.entry_step + self.config.corridor_transit)
        return inside.sum(axis=1)

    def steps_until_open(self) -> np.ndarray:
        c = self.config
        headway_wait = np.maximum(self.next_headway_step - self.t, 0)
        inside = (self.status == MERGED) & (self.t < self.entry_step + c.corridor_transit)
        release = np.where(inside, self.entry_step + c.corridor_transit, _NEVER).min(axis=1)
        corridor_wait = np.where(inside.sum(axis=1) >= c.corridor_capacity, release - self.t, 0)
        return np.maximum(headway_wait, corridor_wait)

    def current_delays(self) -> np.ndarray:
        """Steps lost so far relative to flying the same distance at full speed."""
        progress = np.ceil((self.lengths[self.branch] - self.x) / SPEEDS[FAST]).astype(np.int64)
        running = np.maximum(self.t - self.scheduled - progress, 0)
        return np.where(self.status == MERGED, self.merge_step - self.scheduled - self.free_flow, running)

    def final_delays(self) -> np.ndarray:
        """Delay per aircraft; anything unserved is censored at the horizon."""
        censored = np.maximum(self.config.horizon - self.scheduled - self.free_flow, 0)
        served = self.merge_step - self.scheduled - self.free_flow
        return np.where(self.status == MERGED, served, censored)

    def _positions(self) -> np.ndarray:
        return self.branch_dirs[self.branch] * self.x[..., None]

    def _neighbours(self, radius: float) -> np.ndarray:
        positions = self._positions()
        offsets = positions[:, None, :, :] - positions[:, :, None, :]
        within = (offsets**2).sum(axis=-1) <= radius**2
        active = self.active
        adjacency = within & active[:, None, :] & active[:, :, None]
        adjacency &= ~np.eye(self.config.num_aircraft, dtype=bool)[None]
        return adjacency

    def _activate_due(self) -> None:
        """Release at most one due aircraft per branch, once the entry fix is clear."""
        c = self.config
        due = (self.status == PENDING) & (self.ready_step <= self.t)
        if not due.any():
            return
        for b, length in enumerate(self.lengths):
            on_branch = self.branch == b
            blocked = (self.active & on_branch & (self.x > length - c.separation)).any(axis=1)
            candidates = due & on_branch
            candidates[blocked] = False
            envs = np.flatnonzero(candidates.any(axis=1))
            if envs.size == 0:
                continue
            first = np.where(candidates[envs], self.ready_step[envs], _NEVER).argmin(axis=1)
            self.status[envs, first] = ACTIVE
            self.airborne[envs, first] = True
            self.x[envs, first] = length

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Advance one step.

        Returns observations, base rewards, unit-weight fairness transfers, and
        whether the episode has reached its horizon.
        """
        c = self.config
        active = self.active
        levels = delay_levels(self.current_delays(), c.delay_bin, c.num_levels)
        radio_links = self._neighbours(c.comm_radius)
        was_ready = self.ready
        was_airborne = self.airborne & (self.status <= ACTIVE)

        self.x = np.where(active, self.x - SPEEDS[actions], self.x)

        crossing = active & (self.x <= 0)
        gate_open = self.steps_until_open() == 0
        sole_entrant = crossing.sum(axis=1) == 1
        merged = crossing & (gate_open & sole_entrant)[:, None]
        conflicted = crossing & ~merged

        self.status[merged] = MERGED
        self.entry_step[merged] = self.t
        self.merge_step[merged] = self.t + 1
        self.airborne[merged] = False
        entered = merged.any(axis=1)
        self.next_headway_step[entered] = self.t + c.headway

        self.status[conflicted] = PENDING
        self.ready_step[conflicted] = self.t + 1 + c.go_around_steps
        self.x[conflicted] = self.lengths[self.branch][conflicted]
        self.fix_step[conflicted] = _NEVER
        self.gate_conflicts += conflicted.sum(axis=1)

        burn = np.where(active, BURN_RATES[actions], BURN_RATES[HOLD])
        still_airborne = was_airborne & ~merged
        self.battery = np.where(still_airborne, self.battery - burn, self.battery)
        diverted = still_airborne & (self.battery <= 0)
        self.status[diverted] = DIVERTED
        self.airborne[diverted] = False

        tailgating = self._update_in_trail()

        self.t += 1
        self._activate_due()
        self.fix_step = np.where(self.ready & (self.fix_step == _NEVER), self.t, self.fix_step)

        rewards = (
            c.merge_reward * merged
            - c.delay_cost * was_airborne
            - c.conflict_penalty * conflicted
            - c.separation_penalty * tailgating
            - c.diversion_penalty * diverted
        )
        payments = merge_payments(c.transfer_rule, levels, merged, radio_links, was_ready, c.num_levels)
        transfers = settle(payments)
        return self.observe(), rewards, transfers, self.t >= c.horizon

    def _update_in_trail(self) -> np.ndarray:
        """Count new in-trail losses of separation; return aircraft at fault (the follower)."""
        c = self.config
        active = self.active
        pairs = self.same_branch & active[:, None, :] & active[:, :, None]
        gaps = self.x[:, :, None] - self.x[:, None, :]
        violating = pairs & (np.abs(gaps) < c.separation)
        self.in_trail_events += (violating & ~self.in_trail_prev).sum(axis=(1, 2)) // 2
        self.in_trail_prev = violating
        return (violating & (gaps >= 0)).any(axis=2)

    def branch_gaps(self) -> tuple[np.ndarray, np.ndarray]:
        """Distance to the nearest active aircraft ahead and behind on the same branch."""
        active = self.active
        pairs = self.same_branch & active[:, None, :] & active[:, :, None]
        gaps = self.x[:, :, None] - self.x[:, None, :]
        ahead = np.where(pairs & (gaps >= 0), gaps, np.inf).min(axis=2)
        behind = np.where(pairs & (gaps < 0), -gaps, np.inf).min(axis=2)
        return ahead, behind

    def observe(self) -> np.ndarray:
        c = self.config
        obs = np.zeros((c.num_envs, c.num_aircraft, OBS_DIM), dtype=np.float32)
        ready = self.ready
        delays = self.current_delays()
        ahead, behind = self.branch_gaps()
        sees_gate = self.x <= c.sensing_radius
        gate_wait = np.minimum(self.steps_until_open() / c.corridor_transit, 1.0)[:, None]
        sensed = self._neighbours(c.sensing_radius)

        obs[..., 0] = self.x / self.lengths.max()
        obs[..., 1] = ready
        obs[..., 2] = self.battery / c.battery_range[1]
        obs[..., 3] = np.minimum(delays / (c.delay_bin * c.num_levels), 1.0)
        obs[..., 4] = np.minimum(ahead / c.sensing_radius, 1.0)
        obs[..., 5] = np.minimum(behind / c.sensing_radius, 1.0)
        obs[..., 6] = np.where(sees_gate, gate_wait, 1.0)
        obs[..., 7] = sees_gate
        obs[..., 8] = np.minimum((sensed & ready[:, None, :]).sum(axis=2) / 4.0, 1.0)
        obs[..., 9] = 1.0 - self.t / c.horizon

        if c.signal_enabled:
            levels = delay_levels(delays, c.delay_bin, c.num_levels)
            contenders = self._neighbours(c.comm_radius) & ready[:, None, :]
            count = np.maximum(contenders.sum(axis=2), 1)
            contender_levels = levels[:, None, :] * contenders
            higher = (contender_levels > levels[:, :, None]) & contenders
            tied = (contender_levels == levels[:, :, None]) & contenders
            scale = c.num_levels - 1
            obs[..., 10] = levels / scale
            obs[..., 11] = contender_levels.max(axis=2) / scale
            obs[..., 12] = higher.sum(axis=2) / count
            obs[..., 13] = tied.sum(axis=2) / count
            obs[..., 14] = ready & ~(higher | tied).any(axis=2)
        obs[~self.active] = 0.0
        return obs
