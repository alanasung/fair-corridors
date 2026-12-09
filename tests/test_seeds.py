import pytest

from fair_corridors.experiment import PROFILES
from fair_corridors.seeds import (
    DEV_SEEDS,
    EVAL_OFFSET,
    HEURISTIC_OFFSET,
    POLICY_OFFSET,
    REPORT_SEEDS,
    RETIRED_SEEDS,
    SEEN_SEEDS,
    check_reportable,
)


def test_reported_seeds_were_never_used_for_development():
    assert not set(REPORT_SEEDS) & SEEN_SEEDS
    assert set(DEV_SEEDS) | set(RETIRED_SEEDS) == SEEN_SEEDS
    assert len(REPORT_SEEDS) >= 5


def test_only_the_full_profile_uses_reported_seeds():
    assert PROFILES["full"].seeds == REPORT_SEEDS
    for name, profile in PROFILES.items():
        if name != "full":
            assert set(profile.seeds) <= SEEN_SEEDS, name


def test_derived_streams_of_development_and_reported_seeds_never_coincide():
    def streams(seeds):
        return {offset + s for s in seeds for offset in (0, EVAL_OFFSET, POLICY_OFFSET, HEURISTIC_OFFSET)}

    assert max(SEEN_SEEDS | set(REPORT_SEEDS)) < EVAL_OFFSET
    assert not streams(SEEN_SEEDS) & streams(REPORT_SEEDS)


@pytest.mark.parametrize("seed", [0, 4, 100])
def test_development_seeds_cannot_be_reported(seed):
    with pytest.raises(ValueError, match="informed design choices"):
        check_reportable([*REPORT_SEEDS, seed])
    check_reportable(REPORT_SEEDS)
