"""Render result tables into the README so reported numbers always come from results.json."""

import json
import sys
from pathlib import Path

START_MARKER = "<!-- results:start -->"
END_MARKER = "<!-- results:end -->"

METHOD_LABELS = {
    "fcfs": "FCFS (central)",
    "priority": "Lowest battery first (central)",
    "selfish_ippo": "Selfish IPPO",
    "team_reward_ippo": "Team-reward IPPO",
    "signal_only": "Signal only (w=0)",
    "fair_w1": "Signal + gap transfers (w=1, original rule)",
}
TABLE_METRICS = {
    "throughput_per_100_steps": "Throughput /100 steps",
    "service_rate": "Served",
    "mean_delay": "Mean delay",
    "p95_delay": "P95 delay",
    "gini_delay": "Gini",
    "violations_per_100_aircraft": "Violations /100 aircraft",
    "diversion_rate": "Diverted",
}


def _cell(stats: dict, digits: int = 3) -> str:
    return f"{stats['mean']:.{digits}f} ± {stats['ci95']:.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


HEADLINE_LABEL = "Signal + displacement transfers (w=1)"


def _label(method: str, headline: str) -> str:
    return f"**{HEADLINE_LABEL}**" if method == headline else METHOD_LABELS[method]


def method_table(results: dict) -> str:
    headline = results["meta"]["headline_method"]
    cell = results["meta"]["train_cell"]
    rows = [
        [_label(m, headline)] + [_cell(results["methods"][m][cell][k]) for k in TABLE_METRICS]
        for m in (*METHOD_LABELS, headline)
    ]
    return _table(["Method", *TABLE_METRICS.values()], rows)


def paired_table(results: dict) -> str:
    cell = results["meta"]["train_cell"]
    metrics = ("throughput_per_100_steps", "mean_delay", "p95_delay", "gini_delay", "violations_per_100_aircraft")
    rows = []
    for baseline, comparison in results["paired_vs_headline"][cell].items():
        row = [METHOD_LABELS[baseline]]
        for metric in metrics:
            stats = comparison[metric]
            mark = "" if stats["ci_excludes_zero"] else " (n.s.)"
            row.append(f"{stats['mean']:+.3f} ± {stats['ci95']:.3f}{mark}")
        rows.append(row)
    return _table(["Baseline", *(TABLE_METRICS[m] for m in metrics)], rows)


def pareto_table(results: dict) -> str:
    rows = [
        [
            f"{p['fairness_weight']:g}",
            _cell(p["throughput_per_100_steps"]),
            _cell(p["gini_delay"]),
            f"{100 * p['price_of_fairness']['mean']:+.2f}% ± {100 * p['price_of_fairness']['ci95']:.2f}",
            f"{100 * p['gini_reduction']['mean']:+.2f}% ± {100 * p['gini_reduction']['ci95']:.2f}",
        ]
        for p in results["pareto"]
    ]
    return _table(["Fairness weight", "Throughput /100 steps", "Gini", "Price of fairness", "Gini reduction"], rows)


def generalization_table(results: dict) -> str:
    meta = results["meta"]
    headline = meta["headline_method"]
    methods = ("selfish_ippo", meta["original_rule_method"], headline, "fcfs")
    rows = []
    for n in meta["eval_aircraft"]:
        for demand in meta["eval_demands"]:
            cell = f"n{n}_d{demand:g}"
            note = " (train)" if cell == meta["train_cell"] else ""
            row = [f"{n} / {demand:g}{note}"]
            for metric in ("service_rate", "gini_delay"):
                row += [_cell(results["methods"][m][cell][metric]) for m in methods]
            rows.append(row)
    names = ("selfish", "gap rule", "displacement rule", "FCFS")
    header = ["Aircraft / demand", *(f"Served: {n}" for n in names), *(f"Gini: {n}" for n in names)]
    return _table(header, rows)


def render(results: dict) -> str:
    meta = results["meta"]
    return "\n\n".join(
        [
            f"Generated from `results/results.json`: {len(meta['seeds'])} seeds, "
            f"{meta['training_iterations']} training iterations per run, values are mean ± 95% CI "
            f"half-width across seeds. Full run took {meta['runtime_seconds'] / 60:.1f} min "
            f"on {meta['workers']} worker processes ({meta['cpu_count']}-core {meta['platform'].split('-')[0]}).",
            "**Training traffic (12 aircraft, demand 1.0)**",
            method_table(results),
            "**Signal + displacement transfers minus each baseline, paired by seed** "
            "(n.s.: the 95% CI includes zero)",
            paired_table(results),
            "**Fairness-weight sweep, original gap rule (price of fairness is relative to w=0)**",
            pareto_table(results),
            "**Held-out traffic**",
            generalization_table(results),
        ]
    )


def update_readme(readme: Path, results: dict) -> None:
    text = readme.read_text()
    before, rest = text.split(START_MARKER)
    _, after = rest.split(END_MARKER)
    readme.write_text(f"{before}{START_MARKER}\n{render(results)}\n{END_MARKER}{after}")


if __name__ == "__main__":
    update_readme(Path("README.md"), json.loads(Path(sys.argv[1]).read_text()))
