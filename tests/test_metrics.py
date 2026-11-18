import numpy as np
import pytest

from fair_corridors.env import CorridorEnv, EnvConfig, MERGED
from fair_corridors.metrics import episode_metrics, gini, mean_and_ci95


def test_gini_of_equal_values_is_zero():
    assert gini(np.full(10, 4.0)) == 0.0


def test_gini_of_all_zero_delays_is_zero():
    assert gini(np.zeros(5)) == 0.0


def test_gini_when_one_aircraft_bears_all_delay():
    n = 8
    values = np.zeros(n)
    values[0] = 13.0
    assert gini(values) == pytest.approx((n - 1) / n)


def test_gini_matches_mean_absolute_difference_definition():
    values = np.random.default_rng(1).exponential(5.0, 40)
    pairwise = np.abs(values[:, None] - values[None, :]).mean()
    assert gini(values) == pytest.approx(pairwise / (2 * values.mean()))


def test_gini_is_scale_invariant():
    values = np.array([1.0, 2.0, 7.0, 11.0])
    assert gini(values) == pytest.approx(gini(values * 3.5))


def test_gini_rejects_negative_values():
    with pytest.raises(ValueError):
        gini(np.array([-1.0, 2.0]))


def test_confidence_interval_matches_hand_computation():
    stats = mean_and_ci95([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["mean"] == 3.0
    assert stats["ci95"] == pytest.approx(2.776 * np.sqrt(2.5) / np.sqrt(5))


def test_episode_metrics_on_a_constructed_outcome():
    config = EnvConfig(num_envs=1, num_aircraft=4)
    env = CorridorEnv(config, seed=0)
    env.scheduled[:] = 0
    env.free_flow[:] = 6
    env.status[:] = MERGED
    env.merge_step[:] = np.array([[6, 8, 10, 16]])
    env.gate_conflicts[:] = 1
    env.in_trail_events[:] = 1

    metrics = episode_metrics(env)
    assert metrics["mean_delay"] == pytest.approx(4.0)
    assert metrics["p95_delay"] == pytest.approx(np.percentile([0, 2, 4, 10], 95))
    assert metrics["gini_delay"] == pytest.approx(gini(np.array([0.0, 2.0, 4.0, 10.0])))
    assert metrics["service_rate"] == 1.0
    assert metrics["throughput_per_100_steps"] == pytest.approx(4 * 100 / config.horizon)
    assert metrics["violations_per_100_aircraft"] == pytest.approx(50.0)
