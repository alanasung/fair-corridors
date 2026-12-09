"""Render result tables into the README so reported numbers always come from results.json."""

import json
import sys
from pathlib import Path

START_MARKER = "<!-- results:start -->"
END_MARKER = "<!-- results:end -->"
DEV_START_MARKER = "<!-- dev:start -->"
DEV_END_MARKER = "<!-- dev:end -->"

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
    "ippo_gru_randomized": "Recurrent IPPO + broadcast, degraded training",
    "ippo_gru_warm": "Recurrent IPPO, imitation start, degraded training",
    "ippo_gru_warm_before_ppo": "Recurrent imitation of level priority, before PPO",
    "ippo_mlp_warm": "Feed-forward IPPO, imitation start, degraded training",
    "ippo_mlp_warm_before_ppo": "Feed-forward imitation of level priority, before PPO",
}
_FAMILIES = {
    "ippo_gru": "Recurrent IPPO",
    "ippo_gru_warm": "Recurrent IPPO, imitation start",
    "ippo_mlp_warm": "Feed-forward IPPO, imitation start",
}
for _family, _label in _FAMILIES.items():
    for _width in ("narrow", "wide"):
        METHOD_LABELS[f"{_family}_{_width}"] = f"{_label}, {_width} range"
        METHOD_LABELS[f"{_family}_{_width}_before_ppo"] = f"{_label}, {_width} range, before PPO"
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


def methods_in(meta: dict) -> list[str]:
    return [*meta["central"], *meta["decentralized"], *meta["learned"]]


def condition_table(results: dict, metric: str) -> str:
    meta = results["meta"]
    layout = meta["train_layout"]
    rows = [
        [METHOD_LABELS[m]] + [_cell(results["methods"][m][f"{layout}/{c}"][metric]) for c in meta["conditions"]]
        for m in methods_in(meta)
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
        for m in methods_in(meta)
    ]
    return _table(header, rows)


def _short(condition: str) -> str:
    return CONDITION_LABELS[condition].lstrip("+ ")


def comparison_table(results: dict, metric: str, cells: list[str]) -> str:
    """Learned minus the strongest decentralized baseline, one row per learned method."""
    meta = results["meta"]
    comparison = results["comparisons"]
    header = ["Method", *(f"{c.split('/')[0]}, {_short(c.split('/')[1])}" for c in cells)]
    rows = [["*Strongest local baseline*", *(METHOD_LABELS[comparison[c]["strongest_decentralized"]] for c in cells)]]
    for method in meta["learned"]:
        rows.append(
            [METHOD_LABELS[method]]
            + [_diff(comparison[c]["learned"][method][comparison[c]["strongest_decentralized"]][metric]) for c in cells]
        )
    return _table(header, rows)


def contrast_table(results: dict, metric: str) -> str:
    meta = results["meta"]
    layout = meta["train_layout"]
    header = ["Contrast", *(CONDITION_LABELS[c] for c in meta["conditions"])]
    rows = [
        [f"{METHOD_LABELS[item['method']]} minus {METHOD_LABELS[item['baseline']]}"]
        + [_diff(item["cells"][f"{layout}/{c}"][metric]) for c in meta["conditions"]]
        for item in results.get("contrasts", [])
    ]
    return _table(header, rows)


def render(results: dict) -> str:
    meta = results["meta"]
    load = meta["load_average"]
    layout = meta["train_layout"]
    parts = [
        f"Generated from `results/results.json`: {len(meta['seeds'])} reported seeds "
        f"({', '.join(map(str, meta['seeds']))}), {meta['training_iterations']} "
        f"training iterations per learned run, {meta['eval_batches']} batches of 64 evaluation episodes per cell. "
        f"Values are mean ± 95% CI half-width across seeds. The run took {meta['runtime_seconds'] / 60:.1f} min "
        f"on {meta['workers']} worker processes ({meta['cpu_count']}-core {meta['platform'].split('-')[0]}), "
        f"{meta['total_cpu_seconds'] / 60:.0f} CPU-minutes in total; the 1-minute load average was "
        f"{load[0]:g} at the start and {load[3]:g} at the end, with other jobs sharing the machine.",
    ]
    for metric, label in WIDE_METRICS.items():
        parts += [f"**{label}, `{layout}` (training layout)**", condition_table(results, metric)]
    training_cells = [f"{layout}/{c}" for c in meta["conditions"]]
    unseen_cells = [c for c in results["comparisons"] if not c.startswith(f"{layout}/")]
    parts += [
        "**Throughput on layouts never seen in training**",
        transfer_table(results),
        "**Learned minus the strongest decentralized baseline in each cell, paired by seed: throughput, "
        f"`{layout}`** (n.s.: the 95% CI includes zero; the baseline is picked per cell after the fact)",
        comparison_table(results, "throughput_per_100_steps", training_cells),
        "**The same, on unseen layouts: throughput**",
        comparison_table(results, "throughput_per_100_steps", unseen_cells),
        f"**Learned minus the strongest decentralized baseline: mean delay, `{layout}`**",
        comparison_table(results, "mean_delay", training_cells),
    ]
    if results.get("contrasts"):
        parts += [
            f"**Paired contrasts between design choices: throughput, `{layout}`**",
            contrast_table(results, "throughput_per_100_steps"),
            f"**Paired contrasts: violations per 100 aircraft, `{layout}`**",
            contrast_table(results, "violations_per_100_aircraft"),
        ]
    return "\n\n".join(parts)


def render_dev(results: dict) -> str:
    """Candidate settings on development seeds, scored as in `experiment.selection_score`."""
    meta, selection = results["meta"], results["selection"]
    scores = selection["scores"]
    conditions = ", ".join(_short(c) for c in selection["conditions"])
    rows = [[METHOD_LABELS[name], _cell(stats)] for name, stats in scores.items()]
    chosen = ", ".join(f"{_FAMILIES[f]}: {w}" for f, w in selection["chosen"].items())
    return "\n\n".join([
        f"Generated from `results/dev/results.json`: development seeds {', '.join(map(str, meta['seeds']))}, "
        f"{meta['training_iterations']} training iterations. Score: throughput (aircraft per 100 steps) averaged "
        f"over {conditions} on `{meta['train_layout']}`, mean ± 95% CI across seeds.",
        _table(["Method", "Score"], rows),
        f"Chosen training range, by higher mean score: {chosen}.",
    ])


def _replace_block(text: str, start: str, end: str, body: str) -> str:
    before, rest = text.split(start)
    _, after = rest.split(end)
    return f"{before}{start}\n{body}\n{end}{after}"


def update_readme(readme: Path, results: dict) -> None:
    readme.write_text(_replace_block(readme.read_text(), START_MARKER, END_MARKER, render(results)))


def update_readme_dev(readme: Path, results: dict) -> None:
    readme.write_text(_replace_block(readme.read_text(), DEV_START_MARKER, DEV_END_MARKER, render_dev(results)))


if __name__ == "__main__":
    results = json.loads(Path(sys.argv[1]).read_text())
    (update_readme_dev if "selection" in results else update_readme)(Path("README.md"), results)
