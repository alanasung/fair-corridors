"""Figures generated from a results file.

Usage: python -m fair_corridors.plots RESULTS.json  (writes figures/ next to the file)
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fair_corridors.report import CONDITION_LABELS, METHOD_LABELS, methods_in  # noqa: E402

INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"

# Colour follows the method across every figure; dashed lines are hand-designed baselines.
METHOD_STYLES = {
    "fcfs": ("#2a78d6", "s", "--"),
    "fcfs_fallback": ("#0b0b0b", "D", "--"),
    "random_access": ("#eda100", "^", "--"),
    "approach_priority": ("#eb6834", "v", "--"),
    "level_priority": ("#6250d6", "X", "--"),
    "ippo_local": ("#1baf7a", "o", "-"),
    "ippo_signal": ("#e87ba4", "P", "-"),
    "ippo_signal_sampled": ("#e87ba4", "P", ":"),
    "ippo_displaced": ("#52514e", "*", "-"),
    "ippo_signal_randomized": ("#9c6b30", "o", "-"),
    "ippo_gru_randomized": ("#2a78d6", "o", "-"),
    "ippo_gru_warm": ("#c0392b", "D", "-"),
    "ippo_gru_warm_before_ppo": ("#c0392b", "D", ":"),
    "ippo_mlp_warm": ("#7a7a2a", "s", "-"),
    "ippo_mlp_warm_before_ppo": ("#7a7a2a", "s", ":"),
}
# Methods not listed above (development candidates) are drawn in a neutral style.
OTHER_STYLE = ("#9a9893", "o", "-")


def _style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)


def degradation(results: dict, path: Path) -> None:
    meta = results["meta"]
    conditions = list(meta["conditions"])
    metrics = {
        "throughput_per_100_steps": "Throughput (aircraft / 100 steps)",
        "mean_delay": "Mean delay (steps)",
        "violations_per_100_aircraft": "Violations / 100 aircraft",
    }
    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 4.2), facecolor=SURFACE)
    positions = range(len(conditions))
    for ax, (metric, label) in zip(axes, metrics.items()):
        _style_axes(ax)
        for method in methods_in(meta):
            colour, marker, line = METHOD_STYLES.get(method, OTHER_STYLE)
            stats = [results["methods"][method][f"{meta['train_layout']}/{c}"][metric] for c in conditions]
            ax.errorbar(positions, [s["mean"] for s in stats], yerr=[s["ci95"] for s in stats], color=colour,
                        marker=marker, linestyle=line, linewidth=1.5, markersize=5, elinewidth=1,
                        label=METHOD_LABELS[method])
        ax.set_title(label, fontsize=9, color=INK, loc="left")
        ax.set_xticks(list(positions), [CONDITION_LABELS[c] for c in conditions], rotation=30, ha="right",
                      fontsize=7, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=4, loc="lower center")
    fig.suptitle(f"{meta['train_layout']}: mean and 95% CI over {len(meta['seeds'])} seeds",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def learning_curves(results: dict, path: Path) -> None:
    curves = results["learning_curves"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=SURFACE)
    panels = (("service_rate", "Share of aircraft served"), ("violations_per_100_aircraft", "Violations / 100 aircraft"))
    for ax, (metric, label) in zip(axes, panels):
        _style_axes(ax)
        for method, curve in curves.items():
            colour, _, _ = METHOD_STYLES.get(method, OTHER_STYLE)
            ax.plot(curve["iteration"], curve[metric], color=colour, linewidth=2, label=METHOD_LABELS[method])
        ax.set_xlabel("Training iteration", fontsize=9, color=INK)
        ax.set_title(label, fontsize=10, color=INK, loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def make_figures(results: dict, output_dir: Path) -> None:
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    degradation(results, figures / "degradation.png")
    learning_curves(results, figures / "learning_curves.png")


if __name__ == "__main__":
    source = Path(sys.argv[1])
    make_figures(json.loads(source.read_text()), source.parent)
