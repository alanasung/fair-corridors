import json
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

from fair_corridors.plots import make_figures  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def test_figures_are_written_from_smoke_results(tmp_path):
    path = REPO / "results" / "smoke" / "results.json"
    if not path.exists():
        pytest.skip("run make smoke first")
    make_figures(json.loads(path.read_text()), tmp_path)
    for name in ("degradation.png", "learning_curves.png"):
        assert (tmp_path / "figures" / name).stat().st_size > 10_000
