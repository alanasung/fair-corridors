import numpy as np
import pytest
from conftest import place_aircraft

from fair_corridors.env import FAST, HOLD, MERGED, CorridorEnv, EnvConfig
from fair_corridors.evaluate import evaluate
from fair_corridors.heuristics import HEURISTICS, first_come_first_served, lowest_battery_first


@pytest.mark.parametrize("name", HEURISTICS)
@pytest.mark.parametrize("aircraft,demand", [(8, 0.7), (12, 1.0), (24, 1.3)])
def test_sequenced_baselines_never_lose_separation(name, aircraft, demand):
    config = EnvConfig(num_envs=32, num_aircraft=aircraft, demand=demand)
    metrics = evaluate(HEURISTICS[name], config, seed=2, batches=2)
    assert metrics["violations_per_100_aircraft"] == 0.0


def test_fcfs_grants_the_gate_to_the_earliest_arrival_at_the_fix(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [1.0, 1.0], [0, 1])
    env.fix_step = np.array([[9, 4]])
    assert first_come_first_served(env, None)[0].tolist() == [HOLD, FAST]


def test_priority_rule_grants_the_gate_to_the_lowest_battery(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [1.0, 1.0], [0, 1], battery=[12.0, 30.0])
    assert lowest_battery_first(env, None)[0].tolist() == [FAST, HOLD]


def test_nobody_is_granted_a_closed_gate(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [1.0, 1.0], [0, 1])
    env.next_headway_step[:] = 2
    assert first_come_first_served(env, None)[0].tolist() == [HOLD, HOLD]


def test_follower_does_not_overtake_its_branch_leader(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [1.0, 2.0], [0, 0])
    env.next_headway_step[:] = 5
    assert first_come_first_served(env, None)[0, 1] == HOLD


@pytest.mark.parametrize("name", HEURISTICS)
def test_sequenced_baselines_serve_light_traffic_completely(name):
    config = EnvConfig(num_envs=16, num_aircraft=8, demand=0.7)
    env = CorridorEnv(config, seed=4)
    obs = env.reset()
    done = False
    while not done:
        obs, _, _, done = env.step(HEURISTICS[name](env, obs))
    assert (env.status == MERGED).mean() > 0.95
