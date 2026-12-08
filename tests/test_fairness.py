import numpy as np
import pytest

from fair_corridors.fairness import TRANSFER_RULES, delay_levels, merge_payments, settle


def adjacency(n: int) -> np.ndarray:
    return ~np.eye(n, dtype=bool)[None]


def transfers(levels, merged, links=None, ready=None, rule="neighbours"):
    levels, merged = np.array(levels), np.array(merged)
    links = adjacency(levels.shape[1]) if links is None else links
    ready = np.ones(levels.shape, dtype=bool) if ready is None else np.array(ready)
    contenders = links & ready[:, None, :]
    return settle(merge_payments(rule, levels, merged, links, contenders, num_levels=8))


def test_delay_levels_quantize_and_saturate():
    levels = delay_levels(np.array([0, 3, 4, 31, 32, 500]), bin_width=4, num_levels=8)
    assert levels.tolist() == [0, 0, 1, 7, 7, 7]


def test_merging_ahead_of_a_more_delayed_neighbour_pays_that_neighbour():
    assert transfers([[1, 5]], [[True, False]])[0].tolist() == pytest.approx([-4 / 7, 4 / 7])


def test_most_delayed_aircraft_merging_pays_nothing():
    for rule in TRANSFER_RULES:
        assert (transfers([[5, 1]], [[True, False]], rule=rule) == 0).all()


def test_no_transfer_without_a_radio_link():
    links = np.zeros((1, 2, 2), dtype=bool)
    for rule in TRANSFER_RULES:
        assert (transfers([[1, 5]], [[True, False]], links=links, rule=rule) == 0).all()


def test_payment_is_averaged_over_neighbours():
    result = transfers([[0, 7, 0]], [[True, False, False]])
    assert result[0].tolist() == pytest.approx([-0.5, 0.5, 0.0])


def test_contender_rule_pays_only_aircraft_ready_at_the_gate():
    result = transfers([[0, 7, 7]], [[True, False, False]], ready=[[True, True, False]], rule="contenders")
    assert result[0].tolist() == pytest.approx([-1.0, 1.0, 0.0])


def test_displaced_rule_hands_the_whole_slot_value_to_more_delayed_contenders():
    result = transfers(
        [[1, 2, 6, 0, 5]],
        [[True, False, False, False, False]],
        ready=[[True, True, True, True, False]],
        rule="displaced",
    )
    # Aircraft 1 and 2 are ready and more delayed; 3 is less delayed; 4 is not ready.
    assert result[0].tolist() == pytest.approx([-1.0, 0.5, 0.5, 0.0, 0.0])


def test_unknown_transfer_rule_is_rejected():
    with pytest.raises(ValueError):
        transfers([[0, 1]], [[True, False]], rule="everyone")


@pytest.mark.parametrize("rule", TRANSFER_RULES)
def test_transfers_are_budget_balanced_on_random_states(rule):
    rng = np.random.default_rng(0)
    for _ in range(50):
        levels = rng.integers(0, 8, (4, 10))
        merged = rng.random((4, 10)) < 0.3
        ready = rng.random((4, 10)) < 0.5
        links = rng.random((4, 10, 10)) < 0.5
        links = (links | links.transpose(0, 2, 1)) & ~np.eye(10, dtype=bool)[None]
        result = transfers(levels, merged, links, ready, rule)
        assert np.abs(result.sum(axis=1)).max() < 1e-9
