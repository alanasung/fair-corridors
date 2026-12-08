"""Render result tables into the README so reported numbers always come from results.json."""

import json
import sys
from pathlib import Path

START_MARKER = "<!-- results:start -->"
END_MARKER = "<!-- results:end -->"

METHOD_LABELS = {
    "fcfs": "FCFS (central)",
    "fcfs_fallback": "FCFS + level-priority fallback (central)",
    "random_access": "Random access (local)",
    "approach_priority": "Approach priority (local)",
    "level_priority": "Level priority (local + broadcast)",
    "ippo_local": "IPPO, sensing only",
    "ippo_signal": "IPPO + broadcast",
    "ippo_signal_sampled": "IPPO + broadcast, sampled actions",
    "ippo_displaced": "IPPO + broadcast + displacement transfers",
    "ippo_signal_randomized": "IPPO + broadcast, trained on degraded information",
}
CONDITION_LABELS = {
    "intact": "Intact",
    "link_down": "Link down 30%",
    "loss50_miss10": "+ loss 50%, miss 10%",
    "loss90_miss20": "+ loss 90%, miss 20%",
    "silent_miss10": "+ no broadcasts, miss 10%",
    "silent_miss30": "+ no broadcasts, miss 30%",
}
WIDE_METRICS = {
    "throughput_per_100_steps": "Throughput (aircraft per 100 steps)",
    "mean_delay": "Mean delay (steps)",
    "violations_per_100_aircraft": "Violations per 100 aircraft",
    "gini_delay": "Gini coefficient of delay",
}


def _cell(stats: dict, digits: int = 2) -> str:
    return f"{stats['mean']:.{digits}f} ± {stats['ci95']:.{digits}f}"


def _diff(stats: dict) -> str:
    mark = "" if stats["ci_excludes_zero"] else " (n.s.)"
    return f"{stats['mean']:+.2f} ± {stats['ci95']:.2f}{mark}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _methods(meta: dict) -> list[str]:
    return [*meta["central"], *meta["decentralized"], *meta["learned"]]


def condition_table(results: dict, metric: str) -> str:
    meta = results["meta"]
    layout = meta["train_layout"]
    rows = [
        [METHOD_LABELS[m]] + [_cell(results["methods"][m][f"{layout}/{c}"][metric]) for c in meta["conditions"]]
        for m in _methods(meta)
    ]
    return _table(["Method", *(CONDITION_LABELS[c] for c in meta["conditions"])], rows)


def transfer_table(results: dict) -> str:
    meta = results["meta"]
    header = ["Method"]
    cells = []
    for layout in meta["transfer_layouts"]:
        for condition in meta["transfer_conditions"]:
            header.append(f"{layout}, {CONDITION_LABELS[condition].lstrip('+ ')}")
            cells.append(f"{layout}/{condition}")
    rows = [
        [METHOD_LABELS[m]] + [_cell(results["methods"][m][c]["throughput_per_100_steps"]) for c in cells]
        for m in _methods(meta)
    ]
    return _table(header, rows)


def comparison_table(results: dict, metric: str) -> str:
    meta = results["meta"]
    rows = []
    for cell, comparison in results["comparisons"].items():
        layout, condition = cell.split("/")
        local = comparison["strongest_decentralized"]
        row = [f"{layout}, {CONDITION_LABELS[condition].lstrip('+ ')}", METHOD_LABELS[local]]
        for method in meta["learned"]:
            row.append(_diff(comparison["learned"][method][local][metric]))
        rows.append(row)
    header = ["Layout, condition", "Strongest local baseline", *(METHOD_LABELS[m] for m in meta["learned"])]
    return _table(header, rows)


def render(results: dict) -> str:
    meta = results["meta"]
    load = meta["load_average"]
    layout = meta["train_layout"]
    parts = [
        f"Generated from `results/results.json`: {len(meta['seeds'])} seeds, {meta['training_iterations']} "
        f"training iterations per learned run, {meta['eval_batches']} batches of 64 evaluation episodes per cell. "
        f"Values are mean ± 95% CI half-width across seeds. The run took {meta['runtime_seconds'] / 60:.1f} min "
        f"on {meta['workers']} worker processes ({meta['cpu_count']}-core {meta['platform'].split('-')[0]}), "
        f"{meta['total_cpu_seconds'] / 60:.0f} CPU-minutes in total; the 1-minute load average was "
        f"{load[0]:g} at the start and {load[3]:g} at the end, with other jobs sharing the machine.",
    ]
    for metric, label in WIDE_METRICS.items():
        parts += [f"**{label}, `{layout}` (training layout)**", condition_table(results, metric)]
    parts += [
        "**Throughput on layouts never seen in training**",
        transfer_table(results),
        "**Learned minus the strongest decentralized baseline in each cell, paired by seed: throughput** "
        "(n.s.: the 95% CI includes zero; the baseline is picked per cell after the fact)",
        comparison_table(results, "throughput_per_100_steps"),
        "**Learned minus the strongest decentralized baseline: mean delay**",
        comparison_table(results, "mean_delay"),
    ]
    return "\n\n".join(parts)


def update_readme(readme: Path, results: dict) -> None:
    text = readme.read_text()
    before, rest = text.split(START_MARKER)
    _, after = rest.split(END_MARKER)
    readme.write_text(f"{before}{START_MARKER}\n{render(results)}\n{END_MARKER}{after}")


if __name__ == "__main__":
    update_readme(Path("README.md"), json.loads(Path(sys.argv[1]).read_text()))
