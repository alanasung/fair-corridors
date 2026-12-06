"""Train every method across seeds, evaluate on seen and unseen traffic, save results.

Usage: python -m fair_corridors.experiment --profile {full,smoke}
"""

import argparse
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from fair_corridors.env import EnvConfig
from fair_corridors.evaluate import evaluate
from fair_corridors.fairness import SIGNAL_BITS_PER_STEP
from fair_corridors.heuristics import HEURISTICS
from fair_corridors.metrics import METRIC_NAMES, mean_and_ci95
from fair_corridors.plots import make_figures
from fair_corridors.ppo import PolicyActor, TrainConfig, train
from fair_corridors.report import update_readme

TRAIN_AIRCRAFT = 12
TRAIN_DEMAND = 1.0
EVAL_AIRCRAFT = (8, 12, 18, 24)
EVAL_DEMANDS = (0.7, 1.0, 1.3)
# Fixed on development seeds (100+) before the reported seeds (0-4) were run.
HEADLINE_WEIGHT = 1.0
# The original gap-scaled rule at the headline weight, kept as a baseline for the
# displacement rule, which was chosen on development seeds 100-102 (see diagnostics.py).
ORIGINAL_RULE_METHOD = "fair_w1"
HEADLINE_METHOD = "displaced_w1"
HISTORY_STRIDE = 10


@dataclass(frozen=True)
class Profile:
    seeds: tuple[int, ...]
    iterations: int
    eval_batches: int
    fairness_weights: tuple[float, ...]
    output_dir: str


PROFILES = {
    "full": Profile((0, 1, 2, 3, 4), 600, 8, (0.5, 1.0, 2.0, 4.0), "results"),
    "smoke": Profile((0, 1), 4, 1, (1.0,), "results/smoke"),
}


@dataclass(frozen=True)
class Method:
    name: str
    signal: bool = False
    team_reward: bool = False
    fairness_weight: float = 0.0
    transfer_rule: str = "neighbours"


def fair_method_name(weight: float) -> str:
    return f"fair_w{weight:g}"


def build_methods(weights: tuple[float, ...]) -> list[Method]:
    return [
        Method("selfish_ippo"),
        Method("team_reward_ippo", team_reward=True),
        Method("signal_only", signal=True),
        *(Method(fair_method_name(w), signal=True, fairness_weight=w) for w in weights),
        Method(HEADLINE_METHOD, signal=True, fairness_weight=HEADLINE_WEIGHT, transfer_rule="displaced"),
    ]


def cell_name(num_aircraft: int, demand: float) -> str:
    return f"n{num_aircraft}_d{demand:g}"


TRAIN_CELL = cell_name(TRAIN_AIRCRAFT, TRAIN_DEMAND)


def eval_configs(signal: bool) -> dict[str, EnvConfig]:
    return {
        cell_name(n, d): EnvConfig(num_envs=64, num_aircraft=n, demand=d, signal_enabled=signal)
        for n in EVAL_AIRCRAFT
        for d in EVAL_DEMANDS
    }


def run_learned(method: Method, seed: int, profile: Profile) -> dict:
    # One thread and deterministic kernels make a run repeat bit-for-bit on the same machine.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cpu_started = time.process_time()
    env_config = EnvConfig(
        num_aircraft=TRAIN_AIRCRAFT,
        demand=TRAIN_DEMAND,
        signal_enabled=method.signal,
        transfer_rule=method.transfer_rule,
    )
    train_config = TrainConfig(
        iterations=profile.iterations,
        fairness_weight=method.fairness_weight,
        team_reward=method.team_reward,
    )
    model, history = train(env_config, train_config, seed)
    cells = {
        cell: evaluate(PolicyActor(model, 20_000 + seed), config, 10_000 + seed, profile.eval_batches)
        for cell, config in eval_configs(method.signal).items()
    }
    return {
        "method": method.name,
        "seed": seed,
        "cells": cells,
        "history": history[::HISTORY_STRIDE],
        "cpu_seconds": time.process_time() - cpu_started,
    }


def run_heuristic(name: str, seed: int, profile: Profile) -> dict:
    cells = {
        cell: evaluate(HEURISTICS[name], config, 10_000 + seed, profile.eval_batches)
        for cell, config in eval_configs(signal=False).items()
    }
    return {"method": name, "seed": seed, "cells": cells, "history": [], "cpu_seconds": 0.0}


def _per_seed(runs: list[dict], method: str, cell: str, metric: str) -> list[float]:
    ordered = sorted((r for r in runs if r["method"] == method), key=lambda r: r["seed"])
    return [r["cells"][cell][metric] for r in ordered]


def summarize_methods(runs: list[dict]) -> dict:
    summary: dict = {}
    for method in sorted({r["method"] for r in runs}):
        cells = next(r["cells"] for r in runs if r["method"] == method)
        summary[method] = {
            cell: {
                metric: {
                    **mean_and_ci95(_per_seed(runs, method, cell, metric)),
                    "per_seed": _per_seed(runs, method, cell, metric),
                }
                for metric in METRIC_NAMES
            }
            for cell in cells
        }
    return summary


def paired_differences(runs: list[dict], method: str, baselines: list[str], cell: str) -> dict:
    """Seed-paired method-minus-baseline differences; pairs share traffic scenarios."""
    comparison = {}
    for baseline in baselines:
        comparison[baseline] = {}
        for metric in METRIC_NAMES:
            ours = np.array(_per_seed(runs, method, cell, metric))
            theirs = np.array(_per_seed(runs, baseline, cell, metric))
            stats = mean_and_ci95(ours - theirs)
            stats["ci_excludes_zero"] = abs(stats["mean"]) > stats["ci95"]
            comparison[baseline][metric] = stats
    return comparison


def pareto_curve(runs: list[dict], weights: tuple[float, ...]) -> list[dict]:
    """Throughput and fairness along the weight sweep, with the price of fairness.

    Price of fairness is the relative throughput lost against the same signalling
    policy trained with zero fairness weight, paired by seed.
    """
    reference = np.array(_per_seed(runs, "signal_only", TRAIN_CELL, "throughput_per_100_steps"))
    reference_gini = np.array(_per_seed(runs, "signal_only", TRAIN_CELL, "gini_delay"))
    curve = []
    for weight in (0.0, *weights):
        method = "signal_only" if weight == 0.0 else fair_method_name(weight)
        throughput = np.array(_per_seed(runs, method, TRAIN_CELL, "throughput_per_100_steps"))
        fairness = np.array(_per_seed(runs, method, TRAIN_CELL, "gini_delay"))
        curve.append(
            {
                "fairness_weight": weight,
                "method": method,
                "throughput_per_100_steps": mean_and_ci95(throughput),
                "gini_delay": mean_and_ci95(fairness),
                "price_of_fairness": mean_and_ci95((reference - throughput) / reference),
                "gini_reduction": mean_and_ci95((reference_gini - fairness) / reference_gini),
            }
        )
    return curve


def learning_curves(runs: list[dict]) -> dict:
    curves: dict = {}
    for method in sorted({r["method"] for r in runs if r["history"]}):
        histories = [r["history"] for r in runs if r["method"] == method]
        curves[method] = {
            "iteration": [h["iteration"] for h in histories[0]],
            "service_rate": np.mean(
                [[h["service_rate"] for h in history] for history in histories], axis=0
            ).tolist(),
            "gini_delay": np.mean(
                [[h["gini_delay"] for h in history] for history in histories], axis=0
            ).tolist(),
        }
    return curves


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="full")
    parser.add_argument("--seeds", type=int, nargs="+", help="override the profile's seeds")
    parser.add_argument("--out", help="override the profile's output directory")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    args = parser.parse_args()

    profile = PROFILES[args.profile]
    if args.seeds:
        profile = replace(profile, seeds=tuple(args.seeds))
    if args.out:
        profile = replace(profile, output_dir=args.out)

    started = time.time()
    methods = build_methods(profile.fairness_weights)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(run_learned, m, s, profile) for m in methods for s in profile.seeds]
        futures += [pool.submit(run_heuristic, h, s, profile) for h in HEURISTICS for s in profile.seeds]
        runs = []
        for done, future in enumerate(futures, start=1):
            runs.append(future.result())
            print(f"[{done}/{len(futures)}] {runs[-1]['method']} seed {runs[-1]['seed']}", flush=True)

    headline = HEADLINE_METHOD
    baselines = ["selfish_ippo", "team_reward_ippo", "signal_only", ORIGINAL_RULE_METHOD, *HEURISTICS]
    results = {
        "meta": {
            "profile": args.profile,
            "seeds": list(profile.seeds),
            "training_iterations": profile.iterations,
            "train_cell": TRAIN_CELL,
            "eval_aircraft": list(EVAL_AIRCRAFT),
            "eval_demands": list(EVAL_DEMANDS),
            "headline_method": headline,
            "original_rule_method": ORIGINAL_RULE_METHOD,
            "signal_bits_per_aircraft_step": SIGNAL_BITS_PER_STEP,
            "env_config": asdict(EnvConfig()),
            "train_config": asdict(TrainConfig(iterations=profile.iterations)),
            "workers": args.workers,
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "runtime_seconds": round(time.time() - started, 1),
            # Wall-clock time depends on machine load; CPU time is the comparable cost.
            "training_cpu_seconds": round(sum(r["cpu_seconds"] for r in runs), 1),
        },
        "methods": summarize_methods(runs),
        "paired_vs_headline": {
            cell: paired_differences(runs, headline, baselines, cell)
            for cell in eval_configs(signal=False)
        },
        "pareto": pareto_curve(runs, profile.fairness_weights),
        "learning_curves": learning_curves(runs),
    }

    output = Path(profile.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    make_figures(results, output)
    if args.profile == "full" and not args.out:
        update_readme(Path("README.md"), results)
    print(f"wrote {output / 'results.json'} in {results['meta']['runtime_seconds']} s")


if __name__ == "__main__":
    main()
