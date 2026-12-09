"""Seed protocol: which seeds may inform design choices, and which may be reported.

A seed fixes the training traffic, the policy initialization and, through fixed offsets,
the evaluation traffic, so a seed whose results have been looked at while making a
choice can no longer give an unbiased estimate of that choice.

- Development seeds may be used for any pilot, sweep or diagnosis.
- Retired seeds were reported in an earlier round and also informed later choices
  (seed 0 ran the pilot that set two settings of round three). They count as development
  seeds and are never reported again.
- Reported seeds are run once, after every setting is fixed, and only by the `full` profile.
"""

DEV_SEEDS = (100, 101, 102)
RETIRED_SEEDS = (0, 1, 2, 3, 4)
REPORT_SEEDS = (200, 201, 202, 203, 204)

# Seeds whose results have informed a choice.
SEEN_SEEDS = frozenset(DEV_SEEDS) | frozenset(RETIRED_SEEDS)

# Evaluation and policy-sampling streams are derived from the training seed by these offsets.
EVAL_OFFSET = 10_000
POLICY_OFFSET = 20_000
HEURISTIC_OFFSET = 30_000


def check_reportable(seeds: tuple[int, ...] | list[int]) -> None:
    """Refuse to report any seed that has been used for development."""
    leaked = sorted(SEEN_SEEDS.intersection(seeds))
    if leaked:
        raise ValueError(f"seeds {leaked} have informed design choices and cannot be reported")
