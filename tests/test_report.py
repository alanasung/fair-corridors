import json
from pathlib import Path

import numpy as np
import pytest

from fair_corridors.experiment import TRAIN_CELL, paired_differences, pareto_curve
from fair_corridors.metrics import METRIC_NAMES
from fair_corridors.report import END_MARKER, START_MARKER, render, update_readme

REPO = Path(__file__).resolve().parents[1]


def fake_runs(method: str, throughput: list[float], gini: list[float]) -> list[dict]:
    runs = []
    for seed, (tp, g) in enumerate(zip(throughput, gini)):
        metrics = dict.fromkeys(METRIC_NAMES, 1.0)
        metrics.update(throughput_per_100_steps=tp, gini_delay=g)
        runs.append({"method": method, "seed": seed, "cells": {TRAIN_CELL: metrics}, "history": []})
    return runs


def test_price_of_fairness_is_relative_throughput_loss_paired_by_seed():
    runs = fake_runs("signal_only", [10.0, 20.0, 30.0], [0.5, 0.5, 0.5])
    runs += fake_runs("fair_w1", [9.0, 18.0, 27.0], [0.4, 0.4, 0.4])
    curve = pareto_curve(runs, (1.0,))
    assert curve[0]["price_of_fairness"]["mean"] == 0.0
    assert curve[1]["price_of_fairness"]["mean"] == pytest.approx(0.1)
    assert curve[1]["price_of_fairness"]["ci95"] == pytest.approx(0.0, abs=1e-12)
    assert curve[1]["gini_reduction"]["mean"] == pytest.approx(0.2)


def test_paired_differences_cancel_shared_seed_effects():
    runs = fake_runs("a", [10.0, 20.0, 30.0], [0.5, 0.6, 0.7])
    runs += fake_runs("b", [9.0, 19.0, 29.0], [0.5, 0.6, 0.7])
    result = paired_differences(runs, "a", ["b"], TRAIN_CELL)["b"]
    assert result["throughput_per_100_steps"]["mean"] == pytest.approx(1.0)
    assert result["throughput_per_100_steps"]["ci95"] == pytest.approx(0.0, abs=1e-12)
    assert result["throughput_per_100_steps"]["ci_excludes_zero"]
    assert not result["gini_delay"]["ci_excludes_zero"]


def test_update_readme_replaces_only_the_marked_block(tmp_path, monkeypatch):
    monkeypatch.setattr("fair_corridors.report.render", lambda results: "NEW")
    readme = tmp_path / "README.md"
    readme.write_text(f"before\n{START_MARKER}\nold\n{END_MARKER}\nafter\n")
    update_readme(readme, {})
    assert readme.read_text() == f"before\n{START_MARKER}\nNEW\n{END_MARKER}\nafter\n"


def test_readme_tables_match_committed_results():
    path = REPO / "results" / "results.json"
    if not path.exists():
        pytest.skip("no committed full results yet")
    results = json.loads(path.read_text())
    assert render(results) in (REPO / "README.md").read_text()


def test_committed_results_cover_at_least_five_seeds():
    path = REPO / "results" / "results.json"
    if not path.exists():
        pytest.skip("no committed full results yet")
    results = json.loads(path.read_text())
    assert len(results["meta"]["seeds"]) >= 5
    per_seed = results["methods"]["selfish_ippo"][TRAIN_CELL]["gini_delay"]["per_seed"]
    assert len(per_seed) >= 5 and np.std(per_seed) > 0
