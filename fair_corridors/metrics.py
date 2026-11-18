"""Episode metrics and across-seed statistics."""

import numpy as np

from fair_corridors.env import DIVERTED, MERGED, CorridorEnv

# Two-sided 95% Student-t critical values by degrees of freedom.
_T_CRITICAL_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
}

METRIC_NAMES = (
    "throughput_per_100_steps",
    "service_rate",
    "mean_delay",
    "p95_delay",
    "gini_delay",
    "violations_per_100_aircraft",
    "diversion_rate",
)


def gini(values: np.ndarray) -> float:
    """Gini coefficient of non-negative values; defined as 0 when all are zero."""
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    if ordered.size == 0:
        raise ValueError("gini is undefined for an empty array")
    if ordered[0] < 0:
        raise ValueError("gini requires non-negative values")
    total = ordered.sum()
    if total == 0:
        return 0.0
    n = ordered.size
    ranks = np.arange(1, n + 1)
    return float(((2 * ranks - n - 1) * ordered).sum() / (n * total))


def episode_metrics(env: CorridorEnv) -> dict[str, float]:
    """Average each metric over the batch of episodes the environment just finished."""
    c = env.config
    delays = env.final_delays()
    merged = env.status == MERGED
    violations = env.gate_conflicts + env.in_trail_events
    return {
        "throughput_per_100_steps": float(merged.sum(axis=1).mean() * 100 / c.horizon),
        "service_rate": float(merged.mean()),
        "mean_delay": float(delays.mean()),
        "p95_delay": float(np.percentile(delays, 95, axis=1).mean()),
        "gini_delay": float(np.mean([gini(row) for row in delays])),
        "violations_per_100_aircraft": float(violations.mean() * 100 / c.num_aircraft),
        "diversion_rate": float((env.status == DIVERTED).mean()),
    }


def mean_and_ci95(samples: list[float] | np.ndarray) -> dict[str, float]:
    """Sample mean and the half-width of a two-sided 95% t interval."""
    values = np.asarray(samples, dtype=np.float64)
    if values.size < 2:
        raise ValueError("a confidence interval needs at least two samples")
    half_width = _T_CRITICAL_95[values.size - 1] * values.std(ddof=1) / np.sqrt(values.size)
    return {"mean": float(values.mean()), "ci95": float(half_width)}
