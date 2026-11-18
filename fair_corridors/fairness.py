"""Decentralized fairness mechanism: a quantized delay signal and pairwise transfers.

Each airborne aircraft broadcasts a 3-bit delay level, a 1-bit "ready to merge"
flag and a 1-bit "merged this step" flag to neighbours inside radio range. When an
aircraft merges ahead of neighbours that have waited longer, it pays each of them
in proportion to the level gap. Payments are pairwise, so they sum to zero: the
mechanism moves reward between aircraft without changing the team total.
"""

import numpy as np

SIGNAL_BITS_PER_STEP = 5


def delay_levels(delays: np.ndarray, bin_width: int, num_levels: int) -> np.ndarray:
    return np.minimum(delays // bin_width, num_levels - 1).astype(np.int64)


def merge_transfers(
    levels: np.ndarray,
    merged: np.ndarray,
    neighbours: np.ndarray,
    num_levels: int,
) -> np.ndarray:
    """Unit-weight reward transfer for one step.

    Args:
        levels: (envs, aircraft) delay levels before the step.
        merged: (envs, aircraft) True where the aircraft merged this step.
        neighbours: (envs, aircraft, aircraft) symmetric radio adjacency before the step.
        num_levels: number of delay levels, used to scale gaps into [0, 1].

    Returns:
        (envs, aircraft) transfer; each row sums to zero.
    """
    gaps = np.clip(levels[:, None, :] - levels[:, :, None], 0, None) / (num_levels - 1)
    neighbour_count = np.maximum(neighbours.sum(axis=2, keepdims=True), 1)
    payments = gaps * neighbours * merged[:, :, None] / neighbour_count
    return payments.sum(axis=1) - payments.sum(axis=2)
