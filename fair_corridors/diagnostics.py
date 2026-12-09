"""Diagnose why a transfer rule does or does not change behaviour at the gate.

Two measurements on a trained policy:

- Gate behaviour. At every step where an aircraft is ready, the gate is open and at
  least one other ready aircraft is in radio range, record whether it pushes (flies
  fast) and whether some contender is more delayed than it. If the policy defers to
  more delayed aircraft, it pushes less often when it is behind in the queue.
- Transfer incidence. For every merge, how much the merging aircraft pays, and how much
  of that goes to aircraft that were ready at the gate and so could have used the slot.

Usage: python -m fair_corridors.diagnostics  (trains on development seeds 100-102)

This is the round-two analysis on the single merge. The archived numbers in
results/single_merge/diagnostics.json come from the code at tag single-merge-v2;
the current observation vector differs, so a rerun here gives different values.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from fair_corridors.env import FAST, CorridorEnv, EnvConfig
from fair_corridors.evaluate import Policy, evaluate
from fair_corridors.fairness import TRANSFER_RULES, delay_levels, merge_payments
from fair_corridors.metrics import mean_and_ci95
from fair_corridors.ppo import PolicyActor, TrainConfig, train
from fair_corridors.seeds import DEV_SEEDS, EVAL_OFFSET, POLICY_OFFSET


def gate_diagnostics(policy: Policy, env_config: EnvConfig, seed: int, batches: int) -> dict[str, float]:
    env = CorridorEnv(env_config, seed)
    c = env_config
    counts = {"behind": [0, 0], "not_behind": [0, 0]}  # [decisions, pushes]
    merges = paying = 0
    paid = paid_to_contenders = 0.0
    for _ in range(batches):
        obs = env.reset()
        done = False
        while not done:
            levels = delay_levels(env.current_delays(), c.delay_bin, c.num_levels)
            links = env.heard
            ready = env.ready
            contenders = env.heard_contenders()
            gate_open = (env.steps_until_open() == 0)[:, None]
            contested = ready & gate_open & contenders.any(axis=2)
            behind = (contenders & (levels[:, None, :] > levels[:, :, None])).any(axis=2)

            actions = policy(env, obs)
            pushed = actions == FAST
            for key, mask in (("behind", contested & behind), ("not_behind", contested & ~behind)):
                counts[key][0] += int(mask.sum())
                counts[key][1] += int((mask & pushed).sum())

            was_waiting = env.merge_step > env.t + 1
            obs, _, _, done = env.step(actions)
            merged = was_waiting & (env.merge_step == env.t)
            payments = merge_payments(c.transfer_rule, levels, merged, links, contenders, c.num_levels)
            merges += int(merged.sum())
            paying += int((payments.sum(axis=2) > 0).sum())
            paid += float(payments.sum())
            paid_to_contenders += float((payments * contenders).sum())

    def rate(key: str) -> float:
        decisions, pushes = counts[key]
        return pushes / decisions if decisions else float("nan")

    return {
        "push_rate_when_behind": rate("behind"),
        "push_rate_when_not_behind": rate("not_behind"),
        "deference": rate("not_behind") - rate("behind"),
        "contested_decisions_behind_share": counts["behind"][0]
        / max(counts["behind"][0] + counts["not_behind"][0], 1),
        "paying_merge_share": paying / max(merges, 1),
        "mean_payment_when_paying": paid / max(paying, 1),
        "contender_share_of_payments": paid_to_contenders / paid if paid else float("nan"),
    }


def _diagnose(job: tuple[str, float, str, int, int]) -> dict:
    name, weight, rule, seed, iterations = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    env_config = EnvConfig(signal_enabled=True, transfer_rule=rule)
    model = train(env_config, TrainConfig(iterations=iterations, fairness_weight=weight), seed).model
    eval_config = EnvConfig(num_envs=64, signal_enabled=True, transfer_rule=rule)
    stats = gate_diagnostics(PolicyActor(model, POLICY_OFFSET + seed), eval_config, EVAL_OFFSET + seed, 4)
    outcome = evaluate(PolicyActor(model, POLICY_OFFSET + seed), eval_config, EVAL_OFFSET + seed, 4)
    keep = ("throughput_per_100_steps", "mean_delay", "p95_delay", "gini_delay")
    return {"name": name, "seed": seed, **stats, **{key: outcome[key] for key in keep}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEV_SEEDS))
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--out", default="results/diagnostics.json")
    args = parser.parse_args()

    variants = [("signal_only", 0.0, "neighbours")]
    variants += [(f"w1_{rule}", 1.0, rule) for rule in TRANSFER_RULES]
    jobs = [(*variant, seed, args.iterations) for variant in variants for seed in args.seeds]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(_diagnose, jobs))

    summary = {}
    for name, *_ in variants:
        mine = [row for row in rows if row["name"] == name]
        summary[name] = {
            key: mean_and_ci95([row[key] for row in mine])
            for key in mine[0]
            if key not in ("name", "seed")
        }
    output = {"seeds": args.seeds, "iterations": args.iterations, "summary": summary, "rows": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(output, indent=1) + "\n")
    for name, stats in summary.items():
        print(name)
        for key, value in stats.items():
            print(f"  {key:36s} {value['mean']:+.3f} ± {value['ci95']:.3f}")


if __name__ == "__main__":
    main()
