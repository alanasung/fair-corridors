import numpy as np
import pytest

from fair_corridors.fairness import delay_levels, merge_transfers


def adjacency(n: int) -> np.ndarray:
    return ~np.eye(n, dtype=bool)[None]


def test_delay_levels_quantize_and_saturate():
    levels = delay_levels(np.array([0, 3, 4, 31, 32, 500]), bin_width=4, num_levels=8)
    assert levels.tolist() == [0, 0, 1, 7, 7, 7]


def test_merging_ahead_of_a_more_delayed_neighbour_pays_that_neighbour():
    levels = np.array([[1, 5]])
    merged = np.array([[True, False]])
    transfers = merge_transfers(levels, merged, adjacency(2), num_levels=8)
    assert transfers[0].tolist() == pytest.approx([-4 / 7, 4 / 7])


def test_most_delayed_aircraft_merging_pays_nothing():
    levels = np.array([[5, 1]])
    merged = np.array([[True, False]])
    assert (merge_transfers(levels, merged, adjacency(2), num_levels=8) == 0).all()


def test_no_transfer_without_a_radio_link():
    levels = np.array([[1, 5]])
    merged = np.array([[True, False]])
    links = np.zeros((1, 2, 2), dtype=bool)
    assert (merge_transfers(levels, merged, links, num_levels=8) == 0).all()


def test_payment_is_averaged_over_neighbours():
    levels = np.array([[0, 7, 0]])
    merged = np.array([[True, False, False]])
    transfers = merge_transfers(levels, merged, adjacency(3), num_levels=8)
    assert transfers[0].tolist() == pytest.approx([-0.5, 0.5, 0.0])


def test_transfers_are_budget_balanced_on_random_states():
    rng = np.random.default_rng(0)
    for _ in range(50):
        levels = rng.integers(0, 8, (4, 10))
        merged = rng.random((4, 10)) < 0.3
        links = rng.random((4, 10, 10)) < 0.5
        links = (links | links.transpose(0, 2, 1)) & ~np.eye(10, dtype=bool)[None]
        transfers = merge_transfers(levels, merged, links, num_levels=8)
        assert np.abs(transfers.sum(axis=1)).max() < 1e-9
