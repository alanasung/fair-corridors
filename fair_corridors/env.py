"""Vectorized merge-access environment for a network of air corridor approaches.

Aircraft fly inbound along approach segments. Each segment ends at a merge gate.
Passing a gate needs a minimum headway since the last entry at that gate; the
final gate also needs a free slot in the corridor behind it. Simultaneous or
early entries force a go-around, so pushing pays only when others yield. Hovering
drains the battery, so an aircraft that keeps yielding eventually has to divert.
An intermediate gate opens onto a link segment that leads to the next gate.

Local information can be degraded: an aircraft may miss a contender it should
sense, a broadcast may be lost, and the link to a central scheduler may be down.
These draws come from their own random stream, so for one seed every method and
every degradation level faces the same traffic.

All state arrays are (num_envs, num_aircraft). Every environment in a batch shares
one clock, so a batch runs whole episodes and resets together.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from fair_corridors.fairness import delay_levels, merge_payments, settle

HOLD, SLOW, FAST = 0, 1, 2
NUM_ACTIONS = 3
SPEEDS = np.array([0.0, 0.5, 1.0])
# Hover is the most power-hungry regime for an eVTOL; slow cruise is the most efficient.
BURN_RATES = np.array([1.3, 0.8, 1.0])

PENDING, ACTIVE, MERGED, DIVERTED = 0, 1, 2, 3
FINAL_CORRIDOR = -1

OBS_DIM = 16
SIGNAL_OBS = slice(11, 16)
# Distances in observations are scaled by a fixed constant, not by the layout, so one
# policy reads every layout on the same scale.
DISTANCE_SCALE = 12.0

_NEVER = 1 << 30
# Aircraft exactly at a sensing or radio radius count as in range. Without the margin,
# rounding in the position arithmetic decided such pairs by heading.
RANGE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Layout:
    """Approach segments and the gates they feed.

    Gate 0 opens into the final corridor. Every other gate opens onto a link segment
    that ends at another gate. Lower segment indices have right of way under the
    fixed approach-priority convention used by some heuristics and observed by policies.
    """

    name: str
    segment_lengths: tuple[float, ...]
    segment_gates: tuple[int, ...]  # gate at the downstream end of each segment
    gate_exits: tuple[int, ...]  # segment entered after each gate, FINAL_CORRIDOR for gate 0
    entry_weights: tuple[float, ...]  # share of arrivals that start on each segment
    segment_angles: tuple[float, ...]  # heading pointing away from the segment's gate, radians

    @property
    def num_gates(self) -> int:
        return len(self.gate_exits)

    def gate_positions(self) -> np.ndarray:
        positions = np.full((self.num_gates, 2), np.nan)
        positions[0] = 0.0
        while np.isnan(positions).any():
            for gate, link in enumerate(self.gate_exits):
                downstream = self.segment_gates[link] if link != FINAL_CORRIDOR else None
                if downstream is not None and not np.isnan(positions[downstream]).any():
                    angle = self.segment_angles[link]
                    offset = self.segment_lengths[link] * np.array([np.cos(angle), np.sin(angle)])
                    positions[gate] = positions[downstream] + offset
        return positions

    def distance_after_gate(self) -> np.ndarray:
        """Distance from each gate to the final corridor along the route."""
        after = np.zeros(self.num_gates)
        for _ in range(self.num_gates):
            for gate, link in enumerate(self.gate_exits):
                if link != FINAL_CORRIDOR:
                    after[gate] = self.segment_lengths[link] + after[self.segment_gates[link]]
        return after

    def route_lengths(self) -> np.ndarray:
        """Distance from the start of each segment to the final corridor."""
        return np.asarray(self.segment_lengths) + self.distance_after_gate()[list(self.segment_gates)]


def _radial(lengths: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(2 * math.pi * k / len(lengths) for k in range(len(lengths)))


SINGLE_MERGE = Layout(
    name="single_merge",
    segment_lengths=(6.0, 9.0, 12.0),
    segment_gates=(0, 0, 0),
    gate_exits=(FINAL_CORRIDOR,),
    entry_weights=(0.5, 0.3, 0.2),
    segment_angles=_radial((6.0, 9.0, 12.0)),
)

# Two merges in series: two outer approaches meet at gate 1, whose link joins a third
# approach at gate 0. The link has right of way at gate 0 (lowest index).
TWO_MERGES = Layout(
    name="two_merges",
    segment_lengths=(5.0, 9.0, 5.0, 7.0),
    segment_gates=(0, 0, 1, 1),
    gate_exits=(FINAL_CORRIDOR, 0),
    entry_weights=(0.0, 0.4, 0.35, 0.25),
    segment_angles=(0.0, math.pi, math.pi / 3, -math.pi / 3),
)

# Unseen at training time: different lengths and demand split.
TWO_MERGES_STRETCHED = Layout(
    name="two_merges_stretched",
    segment_lengths=(8.0, 6.0, 4.0, 9.0),
    segment_gates=(0, 0, 1, 1),
    gate_exits=(FINAL_CORRIDOR, 0),
    entry_weights=(0.0, 0.25, 0.25, 0.5),
    segment_angles=(0.0, math.pi, math.pi / 3, -math.pi / 3),
)

# Unseen at training time: three merges in a chain, each adding one approach.
THREE_MERGES = Layout(
    name="three_merges",
    segment_lengths=(5.0, 7.0, 5.0, 6.0, 4.0, 5.0),
    segment_gates=(0, 0, 1, 1, 2, 2),
    gate_exits=(FINAL_CORRIDOR, 0, 2),
    entry_weights=(0.0, 0.3, 0.0, 0.25, 0.25, 0.2),
    segment_angles=(0.0, math.pi, math.pi / 2, -math.pi / 2, math.pi / 3, -math.pi / 3),
)

LAYOUTS = {layout.name: layout for layout in (SINGLE_MERGE, TWO_MERGES, TWO_MERGES_STRETCHED, THREE_MERGES)}


@dataclass(frozen=True)
class EnvConfig:
    num_envs: int = 32
    num_aircraft: int = 12
    demand: float = 1.0  # arrival rate as a fraction of final-corridor capacity
    signal_enabled: bool = False
    transfer_rule: str = "neighbours"
    layout: Layout = field(default=SINGLE_MERGE)

    # Degraded information. With randomize_degradation, each environment in a batch
    # draws its miss and loss probabilities uniformly from [0, the value] at reset.
    sensing_miss: float = 0.0  # chance a nearby aircraft goes undetected on a step
    message_loss: float = 0.0  # chance a broadcast is not received on a step
    link_outage: float = 0.0  # long-run share of steps the central scheduler link is down
    outage_burst: float = 8.0  # mean length of a link outage, in steps
    randomize_degradation: bool = False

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
        longest = math.ceil(self.layout.route_lengths().max() / SPEEDS[FAST])
        return self.arrival_window + longest + self.horizon_margin


class CorridorEnv:
    def __init__(self, config: EnvConfig, seed: int):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.noise_rng = np.random.default_rng([seed, 1])
        self.link_rng = np.random.default_rng([seed, 2])
        layout = config.layout
        self.lengths = np.asarray(layout.segment_lengths)
        self.segment_gate = np.asarray(layout.segment_gates)
        self.gate_exit = np.asarray(layout.gate_exits)
        self.route_length = layout.route_lengths()
        self.after_gate = layout.distance_after_gate()
        angles = np.asarray(layout.segment_angles)
        self.segment_dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        self.gate_xy = layout.gate_positions()
        self.reset()

    def reset(self) -> np.ndarray:
        c = self.config
        shape = (c.num_envs, c.num_aircraft)
        self.t = 0
        self.scheduled = np.sort(self.rng.integers(0, c.arrival_window, shape), axis=1)
        self.segment = self.rng.choice(len(self.lengths), shape, p=c.layout.entry_weights)
        self.battery = self.rng.uniform(*c.battery_range, shape)
        self.x = self.lengths[self.segment].copy()
        self.route_total = self.route_length[self.segment]
        self.free_flow = np.ceil(self.route_total / SPEEDS[FAST]).astype(np.int64)
        self.status = np.full(shape, PENDING)
        self.airborne = np.zeros(shape, dtype=bool)
        self.ready_step = self.scheduled.copy()
        self.fix_step = np.full(shape, _NEVER)
        self.entry_step = np.full(shape, -_NEVER)
        self.merge_step = np.full(shape, _NEVER)
        self.next_headway_step = np.zeros((c.num_envs, c.layout.num_gates), dtype=np.int64)
        self.in_trail_prev = np.zeros((c.num_envs, c.num_aircraft, c.num_aircraft), dtype=bool)
        self.gate_conflicts = np.zeros(c.num_envs, dtype=np.int64)
        self.in_trail_events = np.zeros(c.num_envs, dtype=np.int64)
        self._reset_degradation()
        self._activate_due()
        return self.observe()

    def _reset_degradation(self) -> None:
        c = self.config
        scale = self.noise_rng.random((2, c.num_envs)) if c.randomize_degradation else np.ones((2, c.num_envs))
        self.miss_prob = c.sensing_miss * scale[0]
        self.loss_prob = c.message_loss * scale[1]
        if c.link_outage > 0:
            self.link_up = self.link_rng.random(c.num_envs) >= c.link_outage
        else:
            self.link_up = np.ones(c.num_envs, dtype=bool)

    def _update_link(self) -> None:
        """Two-state outage process with the configured long-run down share and burst length."""
        c = self.config
        if c.link_outage <= 0:
            return
        recover = 1.0 / c.outage_burst
        fail = c.link_outage * recover / (1.0 - c.link_outage)
        draw = self.link_rng.random(c.num_envs)
        self.link_up = np.where(self.link_up, draw >= fail, draw < recover)

    @property
    def active(self) -> np.ndarray:
        return self.status == ACTIVE

    @property
    def ready(self) -> np.ndarray:
        """Aircraft close enough to pass their gate on their next fast move."""
        return self.active & (self.x <= SPEEDS[FAST])

    @property
    def gate(self) -> np.ndarray:
        """Gate each aircraft is currently approaching."""
        return self.segment_gate[self.segment]

    def same_gate(self) -> np.ndarray:
        gate = self.gate
        return gate[:, :, None] == gate[:, None, :]

    def has_priority(self) -> np.ndarray:
        """(envs, i, j): j's approach has right of way over i's at a shared gate."""
        return self.same_gate() & (self.segment[:, None, :] < self.segment[:, :, None])

    def corridor_occupancy(self) -> np.ndarray:
        inside = (self.status == MERGED) & (self.t < self.entry_step + self.config.corridor_transit)
        return inside.sum(axis=1)

    def gate_wait(self) -> np.ndarray:
        """Steps until each gate opens, shape (envs, gates)."""
        c = self.config
        wait = np.maximum(self.next_headway_step - self.t, 0)
        inside = (self.status == MERGED) & (self.t < self.entry_step + c.corridor_transit)
        release = np.where(inside, self.entry_step + c.corridor_transit, _NEVER).min(axis=1)
        corridor_wait = np.where(inside.sum(axis=1) >= c.corridor_capacity, release - self.t, 0)
        wait[:, 0] = np.maximum(wait[:, 0], corridor_wait)
        return wait

    def steps_until_open(self) -> np.ndarray:
        """Steps until the gate each aircraft is approaching opens, shape (envs, aircraft)."""
        return np.take_along_axis(self.gate_wait(), self.gate, axis=1)

    def remaining_distance(self) -> np.ndarray:
        return self.x + self.after_gate[self.gate]

    def current_delays(self) -> np.ndarray:
        """Steps lost so far relative to flying the same distance at full speed."""
        progress = np.ceil((self.route_total - self.remaining_distance()) / SPEEDS[FAST]).astype(np.int64)
        running = np.maximum(self.t - self.scheduled - progress, 0)
        return np.where(self.status == MERGED, self.merge_step - self.scheduled - self.free_flow, running)

    def final_delays(self) -> np.ndarray:
        """Delay per aircraft; anything unserved is censored at the horizon."""
        censored = np.maximum(self.config.horizon - self.scheduled - self.free_flow, 0)
        served = self.merge_step - self.scheduled - self.free_flow
        return np.where(self.status == MERGED, served, censored)

    def _positions(self) -> np.ndarray:
        return self.gate_xy[self.gate] + self.segment_dirs[self.segment] * self.x[..., None]

    def _neighbours(self, radius: float) -> np.ndarray:
        positions = self._positions()
        offsets = positions[:, None, :, :] - positions[:, :, None, :]
        within = (offsets**2).sum(axis=-1) <= radius**2 + RANGE_TOLERANCE
        active = self.active
        adjacency = within & active[:, None, :] & active[:, :, None]
        adjacency &= ~np.eye(self.config.num_aircraft, dtype=bool)[None]
        return adjacency

    def _draw_local_information(self) -> None:
        """Sample this step's detections and received broadcasts, (envs, observer, observed)."""
        c = self.config
        shape = (c.num_envs, c.num_aircraft, c.num_aircraft)
        detected = self.noise_rng.random(shape) >= self.miss_prob[:, None, None]
        received = self.noise_rng.random(shape) >= self.loss_prob[:, None, None]
        self.sensed = self._neighbours(c.sensing_radius) & detected
        self.heard = self._neighbours(c.comm_radius) & received

    def _activate_due(self) -> None:
        """Release at most one due aircraft per segment, once the segment entry is clear."""
        c = self.config
        due = (self.status == PENDING) & (self.ready_step <= self.t)
        if not due.any():
            return
        for s, length in enumerate(self.lengths):
            on_segment = self.segment == s
            blocked = (self.active & on_segment & (self.x > length - c.separation)).any(axis=1)
            candidates = due & on_segment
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
        radio_links = self.heard
        contenders = radio_links & self.ready[:, None, :] & self.same_gate()
        was_airborne = self.airborne & (self.status <= ACTIVE)
        gate = self.gate

        self.x = np.where(active, self.x - SPEEDS[actions], self.x)

        crossing = active & (self.x <= 0)
        gate_open = self.steps_until_open() == 0
        passed = np.zeros_like(crossing)
        for g in range(c.layout.num_gates):
            at_gate = crossing & (gate == g)
            passed |= at_gate & (at_gate.sum(axis=1) == 1)[:, None]
        passed &= gate_open
        for g in range(c.layout.num_gates):
            self.next_headway_step[(passed & (gate == g)).any(axis=1), g] = self.t + c.headway
        conflicted = crossing & ~passed
        merged = passed & (self.gate_exit[gate] == FINAL_CORRIDOR)
        handed_over = passed & ~merged

        self.status[merged] = MERGED
        self.entry_step[merged] = self.t
        self.merge_step[merged] = self.t + 1
        self.airborne[merged] = False

        # Passing an intermediate gate puts the aircraft at the start of the link,
        # released as soon as the link entry is clear.
        self.segment = np.where(handed_over, self.gate_exit[gate], self.segment)
        self.x[handed_over] = self.lengths[self.segment][handed_over]
        self.status[handed_over] = PENDING
        self.ready_step[handed_over] = self.t + 1
        self.fix_step[handed_over] = _NEVER

        self.status[conflicted] = PENDING
        self.ready_step[conflicted] = self.t + 1 + c.go_around_steps
        self.x[conflicted] = self.lengths[self.segment][conflicted]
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
        self._update_link()
        self._activate_due()
        self.fix_step = np.where(self.ready & (self.fix_step == _NEVER), self.t, self.fix_step)

        rewards = (
            c.merge_reward * merged
            - c.delay_cost * was_airborne
            - c.conflict_penalty * conflicted
            - c.separation_penalty * tailgating
            - c.diversion_penalty * diverted
        )
        payments = merge_payments(c.transfer_rule, levels, passed, radio_links, contenders, c.num_levels)
        transfers = settle(payments)
        return self.observe(), rewards, transfers, self.t >= c.horizon

    def _same_segment_pairs(self) -> np.ndarray:
        active = self.active
        pairs = self.segment[:, None, :] == self.segment[:, :, None]
        pairs &= ~np.eye(self.config.num_aircraft, dtype=bool)[None]
        return pairs & active[:, None, :] & active[:, :, None]

    def _update_in_trail(self) -> np.ndarray:
        """Count new in-trail losses of separation; return aircraft at fault (the follower)."""
        c = self.config
        pairs = self._same_segment_pairs()
        gaps = self.x[:, :, None] - self.x[:, None, :]
        violating = pairs & (np.abs(gaps) < c.separation)
        self.in_trail_events += (violating & ~self.in_trail_prev).sum(axis=(1, 2)) // 2
        self.in_trail_prev = violating
        return (violating & (gaps >= 0)).any(axis=2)

    def branch_gaps(self) -> tuple[np.ndarray, np.ndarray]:
        """Distance to the nearest active aircraft ahead and behind on the same segment."""
        pairs = self._same_segment_pairs()
        gaps = self.x[:, :, None] - self.x[:, None, :]
        ahead = np.where(pairs & (gaps >= 0), gaps, np.inf).min(axis=2)
        behind = np.where(pairs & (gaps < 0), -gaps, np.inf).min(axis=2)
        return ahead, behind

    def sensed_contenders(self) -> np.ndarray:
        """(envs, i, j): j is ready at i's gate and i detects it this step."""
        return self.sensed & self.ready[:, None, :] & self.same_gate()

    def heard_contenders(self) -> np.ndarray:
        """(envs, i, j): j is ready at i's gate and i received its broadcast this step."""
        return self.heard & self.ready[:, None, :] & self.same_gate()

    def observe(self) -> np.ndarray:
        c = self.config
        self._draw_local_information()
        obs = np.zeros((c.num_envs, c.num_aircraft, OBS_DIM), dtype=np.float32)
        ready = self.ready
        delays = self.current_delays()
        ahead, behind = self.branch_gaps()
        sees_gate = self.x <= c.sensing_radius
        gate_wait = np.minimum(self.steps_until_open() / c.corridor_transit, 1.0)
        sensed = self.sensed_contenders()

        obs[..., 0] = np.minimum(self.x / DISTANCE_SCALE, 1.0)
        obs[..., 1] = ready
        obs[..., 2] = self.battery / c.battery_range[1]
        obs[..., 3] = np.minimum(delays / (c.delay_bin * c.num_levels), 1.0)
        obs[..., 4] = np.minimum(ahead / c.sensing_radius, 1.0)
        obs[..., 5] = np.minimum(behind / c.sensing_radius, 1.0)
        obs[..., 6] = np.where(sees_gate, gate_wait, 1.0)
        obs[..., 7] = sees_gate
        obs[..., 8] = np.minimum(sensed.sum(axis=2) / 4.0, 1.0)
        obs[..., 9] = 1.0 - self.t / c.horizon
        obs[..., 10] = (sensed & self.has_priority()).any(axis=2)

        if c.signal_enabled:
            levels = delay_levels(delays, c.delay_bin, c.num_levels)
            contenders = self.heard_contenders()
            count = np.maximum(contenders.sum(axis=2), 1)
            contender_levels = levels[:, None, :] * contenders
            higher = (contender_levels > levels[:, :, None]) & contenders
            tied_ahead = (contender_levels == levels[:, :, None]) & contenders & self.has_priority()
            scale = c.num_levels - 1
            obs[..., 11] = levels / scale
            obs[..., 12] = contender_levels.max(axis=2) / scale
            obs[..., 13] = higher.sum(axis=2) / count
            obs[..., 14] = ((contender_levels == levels[:, :, None]) & contenders).sum(axis=2) / count
            obs[..., 15] = ready & ~(higher | tied_ahead).any(axis=2)
        obs[~self.active] = 0.0
        return obs
