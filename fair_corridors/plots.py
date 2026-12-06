"""Figures generated from a results dictionary."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"

# Colour follows the method across every figure.
METHOD_STYLES = {
    "fcfs": ("FCFS (central)", "#2a78d6", "s"),
    "priority": ("Lowest battery (central)", "#eb6834", "D"),
    "selfish_ippo": ("Selfish IPPO", "#1baf7a", "o"),
    "team_reward_ippo": ("Team-reward IPPO", "#eda100", "^"),
    "signal_only": ("Signal only", "#e87ba4", "v"),
    "fair_w1": ("Gap transfers (w=1)", "#6250d6", "X"),
    "headline": ("Displacement transfers (w=1)", "#0b0b0b", "P"),
}

METRIC_LABELS = {
    "throughput_per_100_steps": "Throughput (aircraft / 100 steps)",
    "mean_delay": "Mean delay (steps)",
    "p95_delay": "95th percentile delay (steps)",
    "gini_delay": "Gini coefficient of delay",
    "violations_per_100_aircraft": "Violations / 100 aircraft",
}


def _style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)


def _method_keys(results: dict) -> dict[str, str]:
    """Map style keys to result keys, resolving the headline fairness weight."""
    keys = {key: key for key in METHOD_STYLES if key in results["methods"]}
    keys["headline"] = results["meta"]["headline_method"]
    return keys


def method_comparison(results: dict, path: Path) -> None:
    cell = results["meta"]["train_cell"]
    keys = _method_keys(results)
    order = list(keys)[::-1]
    fig, axes = plt.subplots(1, len(METRIC_LABELS), figsize=(13, 3.4), sharey=True, facecolor=SURFACE)
    for ax, (metric, label) in zip(axes, METRIC_LABELS.items()):
        _style_axes(ax)
        for row, key in enumerate(order):
            stats = results["methods"][keys[key]][cell][metric]
            _, colour, marker = METHOD_STYLES[key]
            ax.errorbar(stats["mean"], row, xerr=stats["ci95"], fmt=marker, color=colour,
                        markersize=7, elinewidth=2, capsize=0)
        ax.set_title(label, fontsize=9, color=INK, loc="left")
        ax.set_yticks(range(len(order)), [METHOD_STYLES[k][0] for k in order], fontsize=9, color=INK)
        ax.margins(x=0.15, y=0.12)
    fig.suptitle(f"Training traffic ({cell}): mean and 95% CI over {len(results['meta']['seeds'])} seeds",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def pareto_front(results: dict, path: Path) -> None:
    cell = results["meta"]["train_cell"]
    fig, ax = plt.subplots(figsize=(7.5, 5), facecolor=SURFACE)
    _style_axes(ax)
    curve = results["pareto"]
    gini = [p["gini_delay"]["mean"] for p in curve]
    throughput = [p["throughput_per_100_steps"]["mean"] for p in curve]
    colour = METHOD_STYLES["fair_w1"][1]
    ax.plot(gini, throughput, color=colour, linewidth=2, zorder=2)
    ax.errorbar(gini, throughput, xerr=[p["gini_delay"]["ci95"] for p in curve],
                yerr=[p["throughput_per_100_steps"]["ci95"] for p in curve],
                fmt="o", color=colour, markersize=7, elinewidth=1, label="Gap-rule weight sweep", zorder=3)
    # Low-weight points cluster, so their labels alternate above and below the curve.
    offsets = [(8, 8), (8, -16), (-34, -16), (-30, 8)]
    for index, (point, x, y) in enumerate(zip(curve, gini, throughput)):
        offset = offsets[index] if index < len(offsets) else (8, 8)
        ax.annotate(f"w={point['fairness_weight']:g}", (x, y), xytext=offset,
                    textcoords="offset points", fontsize=8, color=INK)
    keys = _method_keys(results)
    for key in ("selfish_ippo", "team_reward_ippo", "fcfs", "priority", "headline"):
        label, marker_colour, marker = METHOD_STYLES[key]
        stats = results["methods"][keys[key]][cell]
        ax.errorbar(stats["gini_delay"]["mean"], stats["throughput_per_100_steps"]["mean"],
                    xerr=stats["gini_delay"]["ci95"], yerr=stats["throughput_per_100_steps"]["ci95"],
                    fmt=marker, color=marker_colour, markersize=8, elinewidth=1, label=label, zorder=3)
    ax.set_xlabel("Gini coefficient of delay (lower is fairer)", fontsize=9, color=INK)
    ax.set_ylabel("Throughput (aircraft / 100 steps)", fontsize=9, color=INK)
    ax.set_title("Throughput against delay inequality", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def generalization(results: dict, path: Path) -> None:
    meta = results["meta"]
    keys = _method_keys(results)
    metrics = {
        "service_rate": "Share of aircraft served",
        "gini_delay": "Gini coefficient of delay",
        "violations_per_100_aircraft": "Violations / 100 aircraft",
    }
    demands, aircraft = meta["eval_demands"], meta["eval_aircraft"]
    fig, axes = plt.subplots(len(metrics), len(demands), figsize=(11, 7.5), sharex=True,
                             sharey="row", facecolor=SURFACE)
    for row, (metric, label) in enumerate(metrics.items()):
        for col, demand in enumerate(demands):
            ax = axes[row, col]
            _style_axes(ax)
            for key, method in keys.items():
                name, colour, marker = METHOD_STYLES[key]
                cells = [results["methods"][method][f"n{n}_d{demand:g}"][metric] for n in aircraft]
                ax.errorbar(aircraft, [c["mean"] for c in cells], yerr=[c["ci95"] for c in cells],
                            color=colour, marker=marker, markersize=5, linewidth=2, elinewidth=1, label=name)
            if row == 0:
                seen = " (trained at 12 aircraft)" if f"n12_d{demand:g}" == meta["train_cell"] else " (unseen)"
                ax.set_title(f"Demand {demand:g}{seen}", fontsize=9, color=INK, loc="left")
            if col == 0:
                ax.set_ylabel(label, fontsize=9, color=INK)
            if row == len(metrics) - 1:
                ax.set_xlabel("Aircraft per episode", fontsize=9, color=INK)
            ax.set_xticks(aircraft)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=len(keys), loc="lower center")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def learning_curves(results: dict, path: Path) -> None:
    keys = {k: v for k, v in _method_keys(results).items() if v in results["learning_curves"]}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=SURFACE)
    for ax, (metric, label) in zip(axes, (("service_rate", "Share of aircraft served"),
                                          ("gini_delay", "Gini coefficient of delay"))):
        _style_axes(ax)
        for key, method in keys.items():
            curve = results["learning_curves"][method]
            name, colour, _ = METHOD_STYLES[key]
            ax.plot(curve["iteration"], curve[metric], color=colour, linewidth=2, label=name)
        ax.set_xlabel("Training iteration", fontsize=9, color=INK)
        ax.set_title(label, fontsize=10, color=INK, loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def make_figures(results: dict, output_dir: Path) -> None:
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    method_comparison(results, figures / "method_comparison.png")
    pareto_front(results, figures / "pareto_front.png")
    generalization(results, figures / "generalization.png")
    learning_curves(results, figures / "learning_curves.png")
