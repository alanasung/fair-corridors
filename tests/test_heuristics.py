import numpy as np
import pytest
from conftest import place_aircraft

from fair_corridors.env import ACTIVE, FAST, HOLD, LAYOUTS, MERGED, CorridorEnv, EnvConfig
from fair_corridors.evaluate import evaluate
from fair_corridors.heuristics import HEURISTICS, make_heuristic

COLLISION_FREE = ("fcfs", "fcfs_fallback", "approach_priority", "level_priority")


@pytest.mark.parametrize("name", COLLISION_FREE)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_rule_based_baselines_never_lose_separation_with_intact_information(name, layout):
    config = EnvConfig(num_envs=16, num_aircraft=18, demand=1.3, layout=LAYOUTS[layout])
    metrics = evaluate(make_heuristic(name, 0), config, seed=2, batches=2)
    assert metrics["violations_per_100_aircraft"] == 0.0


@pytest.mark.parametrize("name", HEURISTICS)
def test_baselines_serve_light_traffic_on_every_layout(name):
    for layout in LAYOUTS.values():
        config = EnvConfig(num_envs=16, num_aircraft=8, demand=0.7, layout=layout)
        env = CorridorEnv(config, seed=4)
        obs = env.reset()
        done = False
        policy = make_heuristic(name, 0)
        while not done:
            obs, _, _, done = env.step(policy(env, obs))
        assert (env.status == MERGED).mean() > 0.9


def test_fcfs_grants_the_gate_to_the_earliest_arrival_at_the_fix(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [1.0, 1.0], [0, 1])
    env.fix_step = np.array([[9, 4]])
    assert make_heuristic("fcfs", 0)(env, None)[0].tolist() == [HOLD, FAST]


def test_nobody_is_granted_a_closed_gate(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [1.0, 1.0], [0, 1])
    env.next_headway_step[:] = 2
    for name in COLLISION_FREE:
        assert make_heuristic(name, 0)(env, None)[0].tolist() == [HOLD, HOLD]


def test_follower_does_not_overtake_its_branch_leader(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [1.0, 2.0], [0, 0])
    env.next_headway_step[:] = 5
    assert make_heuristic("fcfs", 0)(env, None)[0, 1] == HOLD


def test_central_scheduler_clears_nobody_while_the_link_is_down(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [1.0, 1.0], [0, 1])
    env.link_up[:] = False
    assert make_heuristic("fcfs", 0)(env, None)[0].tolist() == [HOLD, HOLD]
    # The hybrid hands the decision to the local rule: equal delay, so approach 0 goes.
    assert make_heuristic("fcfs_fallback", 0)(env, None)[0].tolist() == [FAST, HOLD]


def test_approach_priority_yields_to_the_lower_segment_index(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [1.0, 1.0], [2, 1])
    assert make_heuristic("approach_priority", 0)(env, None)[0].tolist() == [HOLD, FAST]


def test_a_missed_detection_makes_approach_priority_collide():
    env = CorridorEnv(EnvConfig(num_envs=1, num_aircraft=2, sensing_miss=1.0), seed=0)
    place_aircraft(env, [1.0, 1.0], [2, 1])
    assert make_heuristic("approach_priority", 0)(env, None)[0].tolist() == [FAST, FAST]


def test_level_priority_lets_the_more_delayed_aircraft_go_first(two_aircraft_env):
    env = two_aircraft_env
    place_aircraft(env, [1.0, 1.0], [0, 1])
    env.scheduled = np.array([[0, -12]])
    assert make_heuristic("level_priority", 0)(env, None)[0].tolist() == [HOLD, FAST]


def test_level_priority_falls_back_to_approach_priority_without_broadcasts():
    env = CorridorEnv(EnvConfig(num_envs=1, num_aircraft=2, message_loss=1.0), seed=0)
    place_aircraft(env, [1.0, 1.0], [0, 1])
    env.scheduled = np.array([[0, -12]])
    assert make_heuristic("level_priority", 0)(env, None)[0].tolist() == [FAST, HOLD]


def test_random_access_goes_with_probability_one_over_contenders():
    env = CorridorEnv(EnvConfig(num_envs=4000, num_aircraft=2), seed=0)
    env.x[:] = 1.0
    env.status[:] = ACTIVE
    env.observe()
    actions = make_heuristic("random_access", 0)(env, None)
    assert (actions == FAST).mean() == pytest.approx(0.5, abs=0.02)


def test_unknown_heuristic_is_rejected():
    with pytest.raises(ValueError):
        make_heuristic("oracle", 0)
