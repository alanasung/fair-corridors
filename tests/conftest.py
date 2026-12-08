import numpy as np
import pytest

from fair_corridors.env import ACTIVE, CorridorEnv, EnvConfig


def place_aircraft(env: CorridorEnv, x, segment, battery=None) -> None:
    """Put a single-environment batch into a hand-built state at step 0."""
    x = np.asarray(x, dtype=np.float64)[None]
    env.x = x.copy()
    env.segment = np.asarray(segment)[None]
    env.route_total = env.route_length[env.segment]
    env.free_flow = np.ceil(env.route_total).astype(np.int64)
    env.status = np.full(x.shape, ACTIVE)
    env.airborne = np.ones(x.shape, dtype=bool)
    env.scheduled = np.zeros(x.shape, dtype=np.int64)
    env.ready_step = np.zeros(x.shape, dtype=np.int64)
    env.battery = np.full(x.shape, 40.0) if battery is None else np.asarray(battery, float)[None]
    env.in_trail_prev = np.zeros((1, x.size, x.size), dtype=bool)
    env.observe()


@pytest.fixture
def two_aircraft_env() -> CorridorEnv:
    return CorridorEnv(EnvConfig(num_envs=1, num_aircraft=2), seed=0)

