"""Check whether the learned policy loses only because it was trained too briefly.

Trains the broadcast policy (`ippo_signal`) with a larger iteration budget on the same
seeds and layout as the main experiment, then evaluates it greedily in two cells next to
the decentralized baselines, with seed-paired differences.

Usage: python -m fair_corridors.budget_check  (writes results/budget_check.json)
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from fair_corridors.evaluate import evaluate
from fair_corridors.experiment import LEARNED, PROFILES, eval_configs, train_config
from fair_corridors.heuristics import DECENTRALIZED, make_heuristic
from fair_corridors.metrics import METRIC_NAMES, mean_and_ci95
from fair_corridors.ppo import PolicyActor, TrainConfig, train

METHOD = LEARNED[1]  # ippo_signal
CELLS = ("two_merges/intact", "two_merges/silent_miss10")


def _learned(job: tuple[int, int, int]) -> dict:
    seed, iterations, batches = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, history = train(train_config(METHOD), TrainConfig(iterations=iterations), seed)
    configs = eval_configs(METHOD.signal)
    cells = {c: evaluate(PolicyActor(model, 20_000 + seed, greedy=True), configs[c], 10_000 + seed, batches)
             for c in CELLS}
    curve = [h["service_rate"] for h in history]
    return {"seed": seed, "cells": cells, "service_rate_curve": curve[::25]}


def _baseline(job: tuple[str, int, int]) -> dict:
    name, seed, batches = job
    configs = eval_configs(signal=False)
    cells = {c: evaluate(make_heuristic(name, 30_000 + seed), configs[c], 10_000 + seed, batches) for c in CELLS}
    return {"name": name, "seed": seed, "cells": cells}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--out", default="results/budget_check.json")
    args = parser.parse_args()
    profile = PROFILES["full"]
    seeds, batches = profile.seeds, profile.eval_batches

    started = time.time()
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        learned = list(pool.map(_learned, [(s, args.iterations, batches) for s in seeds]))
        baselines = list(pool.map(_baseline, [(n, s, batches) for n in DECENTRALIZED for s in seeds]))

    summary: dict = {}
    for cell in CELLS:
        ours = {m: np.array([run["cells"][cell][m] for run in learned]) for m in METRIC_NAMES}
        summary[cell] = {"ippo_signal": {m: mean_and_ci95(v) for m, v in ours.items()}}
        for name in DECENTRALIZED:
            theirs = {m: np.array([r["cells"][cell][m] for r in baselines if r["name"] == name]) for m in METRIC_NAMES}
            summary[cell][name] = {m: mean_and_ci95(v) for m, v in theirs.items()}
            summary[cell][f"ippo_signal_minus_{name}"] = {
                m: mean_and_ci95(ours[m] - theirs[m]) for m in METRIC_NAMES
            }
    output = {
        "iterations": args.iterations,
        "seeds": list(seeds),
        "eval_batches": batches,
        "runtime_seconds": round(time.time() - started, 1),
        "load_average_end": [round(v, 1) for v in os.getloadavg()],
        "summary": summary,
        "service_rate_curves": [run["service_rate_curve"] for run in learned],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(output, indent=1) + "\n")
    for cell, rows in summary.items():
        print(cell)
        for name, stats in rows.items():
            tp, viol = stats["throughput_per_100_steps"], stats["violations_per_100_aircraft"]
            print(f"  {name:40s} throughput {tp['mean']:+.2f} ± {tp['ci95']:.2f}"
                  f"  violations {viol['mean']:+.2f} ± {viol['ci95']:.2f}")


if __name__ == "__main__":
    main()
