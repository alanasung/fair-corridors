"""Train learned policies on a two-merge network and compare them with central and
decentralized baselines as local information degrades, then on unseen layouts.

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

from fair_corridors.env import LAYOUTS, TWO_MERGES, EnvConfig
from fair_corridors.evaluate import evaluate
from fair_corridors.fairness import SIGNAL_BITS_PER_STEP
from fair_corridors.heuristics import CENTRAL, DECENTRALIZED, HEURISTICS, make_heuristic
from fair_corridors.metrics import METRIC_NAMES, mean_and_ci95
from fair_corridors.ppo import PolicyActor, TrainConfig, train
from fair_corridors.report import update_readme

TRAIN_LAYOUT = TWO_MERGES
TRAIN_AIRCRAFT = 12
TRAIN_DEMAND = 1.0
# Policies train with intact information, except one variant that draws, per environment
# and episode, a message-loss probability in [0, 0.5] and a sensing-miss probability in
# [0, 0.1]. A single-seed pilot with wider ranges (loss up to 1, miss up to 0.3) never
# learned to coordinate, so the range was narrowed before the reported runs.
RANDOMIZED_DEGRADATION = {"message_loss": 0.5, "sensing_miss": 0.1, "randomize_degradation": True}

# Evaluation conditions, from intact information to no broadcasts and poor sensing.
# Every degraded condition also takes the central link down 30% of the time.
CONDITIONS = {
    "intact": {},
    "link_down": {"link_outage": 0.3},
    "loss50_miss10": {"link_outage": 0.3, "message_loss": 0.5, "sensing_miss": 0.1},
    "loss90_miss20": {"link_outage": 0.3, "message_loss": 0.9, "sensing_miss": 0.2},
    "silent_miss10": {"link_outage": 0.3, "message_loss": 1.0, "sensing_miss": 0.1},
    "silent_miss30": {"link_outage": 0.3, "message_loss": 1.0, "sensing_miss": 0.3},
}
TRANSFER_LAYOUTS = ("single_merge", "two_merges_stretched", "three_merges")
TRANSFER_CONDITIONS = ("intact", "silent_miss10")
HISTORY_STRIDE = 10


@dataclass(frozen=True)
class Profile:
    seeds: tuple[int, ...]
    iterations: int
    eval_batches: int
    output_dir: str


PROFILES = {
    "full": Profile((0, 1, 2, 3, 4), 400, 4, "results"),
    "smoke": Profile((0, 1), 4, 1, "results/smoke"),
}


@dataclass(frozen=True)
class Method:
    name: str
    signal: bool = False
    fairness_weight: float = 0.0
    transfer_rule: str = "neighbours"
    randomized_training: bool = False
    # Also evaluate the same trained policy with sampled actions, reported as NAME_sampled.
    report_sampled: bool = False


LEARNED = (
    Method("ippo_local"),
    Method("ippo_signal", signal=True, report_sampled=True),
    Method("ippo_displaced", signal=True, fairness_weight=1.0, transfer_rule="displaced"),
    Method("ippo_signal_randomized", signal=True, randomized_training=True),
)
# Learned policies are evaluated greedily: the observation now carries a deterministic
# tie-breaker (approach right of way), so sampling is not needed to break symmetry.
LEARNED_NAMES = tuple(
    name for m in LEARNED for name in (m.name, *((f"{m.name}_sampled",) if m.report_sampled else ()))
)


def cell_name(layout: str, condition: str) -> str:
    return f"{layout}/{condition}"


def eval_configs(signal: bool) -> dict[str, EnvConfig]:
    base = EnvConfig(num_envs=64, num_aircraft=TRAIN_AIRCRAFT, demand=TRAIN_DEMAND, signal_enabled=signal)
    cells = {
        cell_name(TRAIN_LAYOUT.name, name): replace(base, layout=TRAIN_LAYOUT, **settings)
        for name, settings in CONDITIONS.items()
    }
    for layout in TRANSFER_LAYOUTS:
        for name in TRANSFER_CONDITIONS:
            cells[cell_name(layout, name)] = replace(base, layout=LAYOUTS[layout], **CONDITIONS[name])
    return cells


def train_config(method: Method) -> EnvConfig:
    return EnvConfig(
        num_aircraft=TRAIN_AIRCRAFT,
        demand=TRAIN_DEMAND,
        layout=TRAIN_LAYOUT,
        signal_enabled=method.signal,
        transfer_rule=method.transfer_rule,
        **(RANDOMIZED_DEGRADATION if method.randomized_training else {}),
    )


def run_learned(method: Method, seed: int, profile: Profile) -> list[dict]:
    # One thread and deterministic kernels make a run repeat bit-for-bit on the same machine.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cpu_started = time.process_time()
    config = TrainConfig(iterations=profile.iterations, fairness_weight=method.fairness_weight)
    model, history = train(train_config(method), config, seed)
    train_cpu = time.process_time() - cpu_started
    modes = {method.name: True, **({f"{method.name}_sampled": False} if method.report_sampled else {})}
    runs = []
    for name, greedy in modes.items():
        cells = {
            cell: evaluate(PolicyActor(model, 20_000 + seed, greedy), env_config, 10_000 + seed, profile.eval_batches)
            for cell, env_config in eval_configs(method.signal).items()
        }
        runs.append({"method": name, "seed": seed, "cells": cells, "history": [], "train_cpu_seconds": 0.0})
    runs[0].update(history=history[::HISTORY_STRIDE], train_cpu_seconds=train_cpu)
    for run in runs:
        run["cpu_seconds"] = (time.process_time() - cpu_started) / len(runs)
    return runs


def run_heuristic(name: str, seed: int, profile: Profile) -> dict:
    cpu_started = time.process_time()
    cells = {
        cell: evaluate(make_heuristic(name, 30_000 + seed), env_config, 10_000 + seed, profile.eval_batches)
        for cell, env_config in eval_configs(signal=False).items()
    }
    return [
        {
            "method": name,
            "seed": seed,
            "cells": cells,
            "history": [],
            "train_cpu_seconds": 0.0,
            "cpu_seconds": time.process_time() - cpu_started,
        }
    ]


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


def paired_difference(runs: list[dict], method: str, baseline: str, cell: str, metric: str) -> dict:
    """Seed-paired method-minus-baseline difference; pairs share traffic and degradation draws."""
    ours = np.array(_per_seed(runs, method, cell, metric))
    theirs = np.array(_per_seed(runs, baseline, cell, metric))
    stats = mean_and_ci95(ours - theirs)
    stats["ci_excludes_zero"] = abs(stats["mean"]) > stats["ci95"]
    return stats


def strongest(runs: list[dict], candidates: tuple[str, ...], cell: str) -> str:
    """Baseline with the highest mean throughput in a cell, chosen after the fact.

    Picking the strongest baseline per cell can only make the learned policies look worse.
    """
    return max(candidates, key=lambda m: np.mean(_per_seed(runs, m, cell, "throughput_per_100_steps")))


def comparisons(runs: list[dict], cells: list[str]) -> dict:
    """Every learned method against the strongest decentralized baseline and the central hybrid."""
    result: dict = {}
    for cell in cells:
        local = strongest(runs, DECENTRALIZED, cell)
        result[cell] = {"strongest_decentralized": local, "learned": {}}
        for method in LEARNED_NAMES:
            result[cell]["learned"][method] = {
                baseline: {m: paired_difference(runs, method, baseline, cell, m) for m in METRIC_NAMES}
                for baseline in (local, "fcfs_fallback")
            }
    return result


def learning_curves(runs: list[dict]) -> dict:
    curves: dict = {}
    for method in sorted({r["method"] for r in runs if r["history"]}):
        histories = [r["history"] for r in runs if r["method"] == method]
        curves[method] = {
            "iteration": [h["iteration"] for h in histories[0]],
            **{
                metric: np.mean([[h[metric] for h in history] for history in histories], axis=0).tolist()
                for metric in ("service_rate", "violations_per_100_aircraft", "gini_delay")
            },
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
    load_before = os.getloadavg()
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(run_learned, m, s, profile) for m in LEARNED for s in profile.seeds]
        futures += [pool.submit(run_heuristic, h, s, profile) for h in HEURISTICS for s in profile.seeds]
        runs = []
        for done, future in enumerate(futures, start=1):
            runs += future.result()
            print(f"[{done}/{len(futures)}] {runs[-1]['method']} seed {runs[-1]['seed']}", flush=True)

    cells = list(eval_configs(signal=False))
    results = {
        "meta": {
            "profile": args.profile,
            "seeds": list(profile.seeds),
            "training_iterations": profile.iterations,
            "eval_batches": profile.eval_batches,
            "train_layout": TRAIN_LAYOUT.name,
            "randomized_degradation": RANDOMIZED_DEGRADATION,
            "conditions": CONDITIONS,
            "transfer_layouts": list(TRANSFER_LAYOUTS),
            "transfer_conditions": list(TRANSFER_CONDITIONS),
            "learned": list(LEARNED_NAMES),
            "central": list(CENTRAL),
            "decentralized": list(DECENTRALIZED),
            "signal_bits_per_aircraft_step": SIGNAL_BITS_PER_STEP,
            "env_config": asdict(EnvConfig(layout=TRAIN_LAYOUT)),
            "train_config": asdict(TrainConfig(iterations=profile.iterations)),
            "workers": args.workers,
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            # Wall-clock time depends on machine load; CPU time is the comparable cost.
            "runtime_seconds": round(time.time() - started, 1),
            "load_average": [round(v, 1) for v in (*load_before, *os.getloadavg())],
            "training_cpu_seconds": round(sum(r["train_cpu_seconds"] for r in runs), 1),
            "total_cpu_seconds": round(sum(r["cpu_seconds"] for r in runs), 1),
        },
        "methods": summarize_methods(runs),
        "comparisons": comparisons(runs, cells),
        "learning_curves": learning_curves(runs),
    }

    output = Path(profile.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    if args.profile == "full" and not args.out:
        update_readme(Path("README.md"), results)
    print(f"wrote {output / 'results.json'} in {results['meta']['runtime_seconds']} s")


if __name__ == "__main__":
    main()
