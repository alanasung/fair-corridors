import numpy as np
import pytest

from fair_corridors.env import ACTIVE, CorridorEnv, EnvConfig


def place_aircraft(env: CorridorEnv, x, branch, battery=None) -> None:
    """Put a single-environment batch into a hand-built state at step 0."""
    x = np.asarray(x, dtype=np.float64)[None]
    env.x = x.copy()
    env.branch = np.asarray(branch)[None]
    env.free_flow = np.ceil(env.lengths[env.branch]).astype(np.int64)
    env.status = np.full(x.shape, ACTIVE)
    env.airborne = np.ones(x.shape, dtype=bool)
    env.scheduled = np.zeros(x.shape, dtype=np.int64)
    env.ready_step = np.zeros(x.shape, dtype=np.int64)
    env.battery = np.full(x.shape, 40.0) if battery is None else np.asarray(battery, float)[None]
    env.same_branch = (env.branch[:, None, :] == env.branch[:, :, None]) & ~np.eye(x.size, dtype=bool)[None]
    env.in_trail_prev = np.zeros((1, x.size, x.size), dtype=bool)


@pytest.fixture
def two_aircraft_env() -> CorridorEnv:
    return CorridorEnv(EnvConfig(num_envs=1, num_aircraft=2), seed=0)

