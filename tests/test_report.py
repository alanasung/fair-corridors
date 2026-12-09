import json
from pathlib import Path

import numpy as np
import pytest

from fair_corridors.experiment import LEARNED, comparisons, learned_names, paired_difference, strongest
from fair_corridors.metrics import METRIC_NAMES
from fair_corridors.report import END_MARKER, START_MARKER, render, update_readme

REPO = Path(__file__).resolve().parents[1]
CELL = "two_merges/intact"


def fake_runs(method: str, throughput: list[float]) -> list[dict]:
    runs = []
    for seed, value in enumerate(throughput):
        metrics = dict.fromkeys(METRIC_NAMES, 1.0)
        metrics["throughput_per_100_steps"] = value
        runs.append({"method": method, "seed": seed, "cells": {CELL: metrics}, "history": []})
    return runs


def test_paired_differences_cancel_shared_seed_effects():
    runs = fake_runs("a", [10.0, 20.0, 30.0]) + fake_runs("b", [9.0, 19.0, 29.0])
    result = paired_difference(runs, "a", "b", CELL, "throughput_per_100_steps")
    assert result["mean"] == pytest.approx(1.0)
    assert result["ci95"] == pytest.approx(0.0, abs=1e-12)
    assert result["ci_excludes_zero"]
    assert not paired_difference(runs, "a", "b", CELL, "gini_delay")["ci_excludes_zero"]


def test_learned_methods_are_compared_with_the_strongest_local_baseline():
    runs = fake_runs("random_access", [1.0, 1.0, 1.0])
    runs += fake_runs("approach_priority", [5.0, 6.0, 7.0])
    runs += fake_runs("level_priority", [4.0, 4.0, 4.0])
    runs += fake_runs("fcfs_fallback", [9.0, 9.0, 9.0])
    learned = learned_names(LEARNED)
    for method in learned:
        runs += fake_runs(method, [3.0, 4.0, 5.0])
    assert strongest(runs, ("random_access", "approach_priority", "level_priority"), CELL) == "approach_priority"
    result = comparisons(runs, [CELL], learned)[CELL]
    assert result["strongest_decentralized"] == "approach_priority"
    diff = result["learned"]["ippo_local"]["approach_priority"]["throughput_per_100_steps"]
    assert diff["mean"] == pytest.approx(-2.0)


def test_update_readme_replaces_only_the_marked_block(tmp_path, monkeypatch):
    monkeypatch.setattr("fair_corridors.report.render", lambda results: "NEW")
    readme = tmp_path / "README.md"
    readme.write_text(f"before\n{START_MARKER}\nold\n{END_MARKER}\nafter\n")
    update_readme(readme, {})
    assert readme.read_text() == f"before\n{START_MARKER}\nNEW\n{END_MARKER}\nafter\n"


def committed_results() -> dict:
    path = REPO / "results" / "results.json"
    if not path.exists():
        pytest.skip("no committed full results yet")
    return json.loads(path.read_text())


def test_readme_tables_match_committed_results():
    assert render(committed_results()) in (REPO / "README.md").read_text()


def test_committed_results_cover_at_least_five_seeds():
    results = committed_results()
    assert len(results["meta"]["seeds"]) >= 5
    per_seed = results["methods"]["ippo_signal"]["two_merges/intact"]["gini_delay"]["per_seed"]
    assert len(per_seed) >= 5 and np.std(per_seed) > 0


def test_smoke_results_render(tmp_path):
    path = REPO / "results" / "smoke" / "results.json"
    if not path.exists():
        pytest.skip("run make smoke first")
    assert "Strongest local baseline" in render(json.loads(path.read_text()))
