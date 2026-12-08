"""Decentralized fairness mechanism: a quantized delay signal and pairwise transfers.

Each airborne aircraft broadcasts a 3-bit delay level, a 1-bit "ready to merge"
flag and a 1-bit "merged this step" flag to neighbours inside radio range. When an
aircraft passes a gate ahead of neighbours that have waited longer, it pays them.
Payments are pairwise, so they sum to zero: the mechanism moves reward between
aircraft without changing the team total. Only broadcasts that were received count.
"""

import numpy as np

SIGNAL_BITS_PER_STEP = 5

# Who a merging aircraft pays, and how much (unit weight; the merge reward is 1):
# - "neighbours": every radio neighbour, the level gap scaled into [0, 1], averaged over
#   all neighbours. This is the original rule.
# - "contenders": the same gap-scaled payment, but only to neighbours that were ready
#   at the same gate and so could have used the slot.
# - "displaced": a flat payment of 1, split among contenders more delayed than the
#   merging aircraft. Taking the slot ahead of them is then worth nothing at weight 1.
TRANSFER_RULES = ("neighbours", "contenders", "displaced")


def delay_levels(delays: np.ndarray, bin_width: int, num_levels: int) -> np.ndarray:
    return np.minimum(delays // bin_width, num_levels - 1).astype(np.int64)


def merge_payments(
    rule: str,
    levels: np.ndarray,
    merged: np.ndarray,
    neighbours: np.ndarray,
    contenders: np.ndarray,
    num_levels: int,
) -> np.ndarray:
    """Unit-weight payments for one step, shape (envs, payer, recipient).

    Args:
        rule: one of TRANSFER_RULES.
        levels: (envs, aircraft) delay levels before the step.
        merged: (envs, aircraft) True where the aircraft passed its gate this step.
        neighbours: (envs, aircraft, aircraft) received radio links before the step.
        contenders: (envs, payer, recipient) links to aircraft ready at the payer's gate.
        num_levels: number of delay levels, used to scale gaps into [0, 1].
    """
    gaps = np.clip(levels[:, None, :] - levels[:, :, None], 0, None)
    if rule == "neighbours":
        recipients, size = neighbours, gaps / (num_levels - 1)
    elif rule == "contenders":
        recipients, size = contenders, gaps / (num_levels - 1)
    elif rule == "displaced":
        recipients = contenders & (gaps > 0)
        size = np.ones(gaps.shape)
    else:
        raise ValueError(f"unknown transfer rule {rule!r}")
    count = np.maximum(recipients.sum(axis=2, keepdims=True), 1)
    return size * recipients * merged[:, :, None] / count


def settle(payments: np.ndarray) -> np.ndarray:
    """Net transfer per aircraft: received minus paid. Each row sums to zero."""
    return payments.sum(axis=1) - payments.sum(axis=2)
