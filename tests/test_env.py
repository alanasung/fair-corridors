import numpy as np
import pytest
from conftest import place_aircraft

from fair_corridors.env import (
    ACTIVE,
    LAYOUTS,
    THREE_MERGES,
    TWO_MERGES,
    DIVERTED,
    FAST,
    HOLD,
    MERGED,
    OBS_DIM,
    PENDING,
    SIGNAL_OBS,
    CorridorEnv,
    EnvConfig,
)


def random_rollout(config: EnvConfig, seed: int):
    """Yield the environment after every step of a uniformly random episode."""
    env = CorridorEnv(config, seed)
    rng = np.random.default_rng(seed)
    done = False
    while not done:
        _, _, _, done = env.step(rng.integers(0, 3, (config.num_envs, config.num_aircraft)))
        yield env


def test_lone_aircraft_at_full_speed_has_zero_delay():
    config = EnvConfig(num_envs=1, num_aircraft=1)
    env = CorridorEnv(config, seed=3)
    while env.status[0, 0] != MERGED:
        env.step(np.full((1, 1), FAST))
    assert env.final_delays()[0, 0] == 0


def test_holding_adds_exactly_one_step_of_delay_per_hold():
    config = EnvConfig(num_envs=1, num_aircraft=1)
    env = CorridorEnv(config, seed=3)
    while env.t < env.scheduled[0, 0]:
        env.step(np.full((1, 1), HOLD))
    for _ in range(5):
        env.step(np.full((1, 1), HOLD))
    while env.status[0, 0] != MERGED:
        env.step(np.full((1, 1), FAST))
    assert env.final_delays()[0, 0] == 5


def test_simultaneous_entries_both_go_around(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [1.0, 1.0], [0, 1])
    env.step(np.array([[FAST, FAST]]))
    assert (env.status[0] == PENDING).all()
    assert env.gate_conflicts[0] == 2
    assert env.airborne[0].all()


def test_entry_inside_headway_is_rejected(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [1.0, 2.0], [0, 1])
    env.step(np.array([[FAST, FAST]]))
    assert env.status[0, 0] == MERGED
    env.step(np.array([[HOLD, FAST]]))
    assert env.status[0, 1] == PENDING
    assert env.gate_conflicts[0] == 1


def test_entry_after_headway_is_accepted(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [1.0, 4.0], [0, 1])
    for _ in range(4):
        env.step(np.array([[FAST, FAST]]))
    assert env.status[0, 1] == MERGED
    assert env.gate_conflicts[0] == 0


def test_battery_depletion_diverts_and_censors_delay(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [5.0, 5.0], [0, 1], battery=[1.0, 40.0])
    env.step(np.array([[HOLD, HOLD]]))
    assert env.status[0, 0] == DIVERTED
    assert env.status[0, 1] == ACTIVE
    assert env.final_delays()[0, 0] == env.config.horizon - env.free_flow[0, 0]


def test_tailgating_counts_one_event_per_onset(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [5.0, 5.5], [0, 0])
    env.step(np.array([[HOLD, HOLD]]))
    env.step(np.array([[HOLD, HOLD]]))
    assert env.in_trail_events[0] == 1


def test_only_the_follower_pays_for_tailgating(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [5.0, 5.5], [0, 0])
    _, rewards, _, _ = env.step(np.array([[HOLD, HOLD]]))
    assert rewards[0, 1] - rewards[0, 0] == pytest.approx(-env.config.separation_penalty)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("seed", range(2))
def test_corridor_capacity_is_never_exceeded(layout, seed):
    config = EnvConfig(num_envs=16, num_aircraft=24, demand=1.3, layout=LAYOUTS[layout])
    for env in random_rollout(config, seed):
        assert env.corridor_occupancy().max() <= config.corridor_capacity


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("seed", range(2))
def test_accepted_entries_respect_headway(layout, seed):
    config = EnvConfig(num_envs=16, num_aircraft=24, demand=1.3, layout=LAYOUTS[layout])
    env = None
    for env in random_rollout(config, seed):
        pass
    for row, status in zip(env.entry_step, env.status):
        entries = np.sort(row[status == MERGED])
        assert (np.diff(entries) >= config.headway).all()


@pytest.mark.parametrize("seed", range(3))
def test_terminal_states_are_absorbing(seed):
    config = EnvConfig(num_envs=8, num_aircraft=12)
    previous = None
    for env in random_rollout(config, seed):
        if previous is not None:
            finished = previous >= MERGED
            assert (env.status[finished] == previous[finished]).all()
        previous = env.status.copy()


@pytest.mark.parametrize("layout", LAYOUTS)
def test_release_onto_a_segment_never_creates_a_conflict(layout):
    config = EnvConfig(num_envs=8, num_aircraft=24, demand=1.3, layout=LAYOUTS[layout])
    seed = 0
    env = CorridorEnv(config, seed)
    done = False
    while not done:
        # Everyone holds, so any loss of separation could only come from a release.
        _, _, _, done = env.step(np.full((8, 24), HOLD))
    assert env.in_trail_events.sum() == 0


def test_same_seed_reproduces_the_same_episode():
    config = EnvConfig(num_envs=4, num_aircraft=12)
    first = [e.x.copy() for e in random_rollout(config, 11)]
    second = [e.x.copy() for e in random_rollout(config, 11)]
    assert all((a == b).all() for a, b in zip(first, second))


@pytest.mark.parametrize("aircraft", [8, 24])
def test_observation_size_does_not_depend_on_aircraft_count(aircraft):
    obs = CorridorEnv(EnvConfig(num_envs=2, num_aircraft=aircraft), seed=0).reset()
    assert obs.shape == (2, aircraft, OBS_DIM)


def test_observations_are_finite_and_bounded():
    config = EnvConfig(num_envs=8, num_aircraft=18, demand=1.3, signal_enabled=True)
    for env in random_rollout(config, 5):
        obs = env.observe()
        assert np.isfinite(obs).all()
        assert obs.min() >= -1e-6 and obs.max() <= 1.0 + 1e-6


def test_signal_features_are_blank_when_signalling_is_disabled():
    config = EnvConfig(num_envs=8, num_aircraft=18, signal_enabled=False)
    for env in random_rollout(config, 5):
        assert (env.observe()[..., SIGNAL_OBS] == 0).all()


def test_aircraft_outside_sensing_range_cannot_see_the_gate(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [1.0, 8.0], [0, 1])
    env.next_headway_step[:] = 2
    obs = env.observe()
    assert obs[0, 0, 7] == 1 and obs[0, 0, 6] < 1
    assert obs[0, 1, 7] == 0 and obs[0, 1, 6] == 1


def stage_payoff(first_action: int, second_action: int) -> float:
    env = CorridorEnv(EnvConfig(num_envs=1, num_aircraft=2), seed=0)
    place_aircraft(env, [1.0, 1.0], [0, 1])
    _, rewards, _, _ = env.step(np.array([[first_action, second_action]]))
    return float(rewards[0, 0])


def test_gate_stage_game_has_chicken_structure():
    push_alone = stage_payoff(FAST, HOLD)
    both_yield = stage_payoff(HOLD, HOLD)
    yield_to_pusher = stage_payoff(HOLD, FAST)
    both_push = stage_payoff(FAST, FAST)
    assert push_alone > both_yield >= yield_to_pusher > both_push


def test_layout_geometry_is_consistent():
    for layout in LAYOUTS.values():
        gates = layout.gate_positions()
        assert np.allclose(gates[0], 0.0)
        for gate, link in enumerate(layout.gate_exits[1:], start=1):
            end = gates[layout.segment_gates[link]]
            angle = layout.segment_angles[link]
            start = end + layout.segment_lengths[link] * np.array([np.cos(angle), np.sin(angle)])
            assert np.allclose(start, gates[gate])
        assert sum(layout.entry_weights) == pytest.approx(1.0)
    assert TWO_MERGES.route_lengths().tolist() == [5.0, 9.0, 10.0, 12.0]
    assert THREE_MERGES.route_lengths().max() == 15.0


def test_lone_aircraft_crosses_two_merges_with_zero_delay():
    config = EnvConfig(num_envs=1, num_aircraft=1, layout=TWO_MERGES)
    env = CorridorEnv(config, seed=0)
    place_aircraft(env, [7.0], [3])
    rewards = []
    while env.status[0, 0] != MERGED:
        _, reward, _, _ = env.step(np.full((1, 1), FAST))
        rewards.append(float(reward[0, 0]))
    assert env.final_delays()[0, 0] == 0
    # Only the final merge is rewarded; passing gate 1 is not.
    assert rewards.count(max(rewards)) == 1 and rewards[-1] == max(rewards)


def test_passing_an_intermediate_gate_moves_the_aircraft_onto_the_link():
    env = CorridorEnv(EnvConfig(num_envs=1, num_aircraft=1, layout=TWO_MERGES), seed=0)
    place_aircraft(env, [1.0], [2])
    env.step(np.full((1, 1), FAST))
    assert env.segment[0, 0] == 0 and env.status[0, 0] == ACTIVE
    assert env.x[0, 0] == TWO_MERGES.segment_lengths[0]
    assert env.next_headway_step[0].tolist() == [0, env.config.headway]


def test_gates_keep_separate_headways():
    env = CorridorEnv(EnvConfig(num_envs=1, num_aircraft=2, layout=TWO_MERGES), seed=0)
    place_aircraft(env, [1.0, 1.0], [1, 2])
    env.step(np.array([[FAST, FAST]]))
    assert env.status[0, 0] == MERGED and env.segment[0, 1] == 0
    assert env.gate_conflicts[0] == 0


def test_contenders_are_only_aircraft_at_the_same_gate():
    env = CorridorEnv(EnvConfig(num_envs=1, num_aircraft=3, layout=THREE_MERGES), seed=0)
    # Aircraft 0 and 1 wait at gate 0; aircraft 2 waits at gate 1, within radio range.
    place_aircraft(env, [1.0, 1.0, 1.0], [1, 0, 3])
    contenders = env.heard_contenders()[0]
    assert contenders[0].tolist() == [False, True, False]
    assert contenders[2].tolist() == [False, False, False]


def test_total_degradation_hides_every_contender():
    config = EnvConfig(num_envs=1, num_aircraft=2, sensing_miss=1.0, message_loss=1.0, signal_enabled=True)
    env = CorridorEnv(config, seed=0)
    place_aircraft(env, [1.0, 1.0], [0, 1])
    assert not env.sensed_contenders().any() and not env.heard_contenders().any()
    obs = env.observe()
    assert (obs[0, :, 8] == 0).all() and (obs[0, :, 13] == 0).all()


def test_degradation_does_not_change_the_traffic():
    intact = CorridorEnv(EnvConfig(num_envs=4), seed=7)
    degraded = CorridorEnv(EnvConfig(num_envs=4, sensing_miss=0.3, message_loss=0.5, link_outage=0.3), seed=7)
    for name in ("scheduled", "segment", "battery"):
        assert (getattr(intact, name) == getattr(degraded, name)).all()


def test_link_outage_matches_its_long_run_share():
    env = CorridorEnv(EnvConfig(num_envs=2000, link_outage=0.3), seed=0)
    down = []
    for _ in range(60):
        env._update_link()
        down.append(1.0 - env.link_up.mean())
    assert np.mean(down) == pytest.approx(0.3, abs=0.02)


def test_randomized_degradation_stays_within_its_range():
    config = EnvConfig(num_envs=500, sensing_miss=0.3, message_loss=1.0, randomize_degradation=True)
    env = CorridorEnv(config, seed=0)
    assert 0 <= env.miss_prob.min() and env.miss_prob.max() <= 0.3
    assert env.loss_prob.std() > 0.2
