# fair-corridors

Merge access in a small network of air corridor approaches, studied as a sequential social dilemma.
Aircraft on several approaches compete for capacity-limited merge gates. The repository asks two questions:

1. **When is a learned decentralized policy worth having?** A central first-come-first-served (FCFS)
   scheduler is very hard to beat when it works. This study takes away what it depends on (its radio link)
   and what decentralized rules depend on (broadcasts and local sensing), and compares learned policies
   with both central and hand-designed decentralized baselines.
2. **Can a low-bandwidth, budget-balanced transfer rule make delays more equal?** This was the focus of
   the earlier single-merge study, summarized [below](#earlier-study-single-merge).

## Problem

Each aircraft controls only its own speed and sees only nearby traffic. Passing a gate requires a minimum
headway since the last aircraft passed it; the final gate also needs a free slot in the corridor behind it.
If two aircraft push at once, both fly a go-around, so pushing pays only when the other yields: the stage
game at a gate has the structure of Chicken (asserted in `tests/test_env.py`). Hovering drains the battery,
so an aircraft that keeps yielding eventually has to divert.

Why decentralize at all? A central scheduler needs a working link to every aircraft. Here the link can be
down for bursts of steps (30% of the time in the degraded conditions), and without a clearance an aircraft
holds. Decentralized rules need something else: broadcasts from other aircraft (which can be lost) and
detection of nearby aircraft (which can be missed). The experiment measures who wins as each degrades.

## Approach

- **Environment** (`fair_corridors/env.py`): vectorized NumPy simulation over a layout of approach segments
  and gates. Training uses `two_merges`: two outer approaches meet at gate 1, whose 5 km link joins a third
  approach at gate 0, the entry to the corridor. `single_merge` (three branches, one gate),
  `two_merges_stretched` (different lengths and demand split) and `three_merges` (a chain of three gates)
  are used only for evaluation. Degradation comes from its own random streams, so every method and every
  degradation level sees the same traffic for a given seed:
  - *sensing miss*: each step, each nearby aircraft is undetected with this probability;
  - *message loss*: each step, each broadcast is not received with this probability;
  - *link outage*: the central link follows a two-state on/off process with the given long-run down share
    and a mean outage of 8 steps.
- **Hand-designed baselines** (`fair_corridors/heuristics.py`), all flying the same approach logic:
  - central: *FCFS* (clears the earliest arrival at each open gate; holds everyone while its link is down) and
    *FCFS + fallback* (switches to level priority while the link is down);
  - decentralized, sensing only: *random access* (with k sensed contenders, go with probability 1/(k+1)) and
    *approach priority* (yield to any sensed contender on an approach with right of way, a fixed geometric rule);
  - decentralized with broadcasts: *level priority* (the most delayed goes first by broadcast 3-bit delay level,
    ties broken by approach priority; contenders that are sensed but not heard fall back to approach priority).
- **Learning** (`fair_corridors/ppo.py`): independent PPO with a shared actor and critic, written directly in
  PyTorch, with GAE over each aircraft's own decision steps. Learned policies observe 16 local features: the
  same information the decentralized baselines use (sensed contenders, whether one has right of way, and, with
  broadcasts, the heard delay levels). Four variants train on `two_merges`: sensing only; with broadcasts;
  with broadcasts and displacement transfers; and with broadcasts under randomized degradation (message loss up
  to 50%, sensing miss up to 10%). Policies are evaluated greedily; the broadcast policy is also evaluated with
  sampled actions.
- **Mechanism** (`fair_corridors/fairness.py`): each aircraft broadcasts 5 bits per step (3-bit delay level,
  ready flag, passed flag). Under the displacement rule, an aircraft that passes a gate ahead of more delayed
  contenders at that gate pays them the merge reward, split equally. Transfers sum to zero.

Policies train with 12 aircraft at demand 1.0 (arrivals at corridor capacity). The evaluation conditions add
degradation step by step, and every degraded condition also takes the central link down 30% of the time.
Delay of an aircraft that is never served is censored at the horizon.

## How to run

Requires Python 3.12 (override with `make PYTHON=...`). Each target creates `.venv` on first use and
runs on CPU only.

```
make test         # unit tests
make smoke        # 2 seeds, 4 iterations, writes results/smoke/ (about 1 minute)
make reproduce    # 5 seeds, writes results/results.json and the tables below
make figures      # figures from results/results.json (RESULTS=... for another file)
make budget-check # trains the broadcast policy for 1000 iterations, writes results/budget_check.json
make repro-check  # runs the smoke profile twice (1 and 2 workers) and checks the results match exactly
```

Learned runs use one thread, deterministic PyTorch kernels and per-run seeds for NumPy and PyTorch, so a
repeat run on the same machine gives identical numbers; CI repeats the smoke profile on Linux and compares
the two results files value by value. Results on a different CPU or library build may differ in the last digits.

Runtimes on a 10-core macOS laptop, 8 worker processes:

| Run | Wall clock | Machine load (1-minute average) |
|---|---|---|
| `make reproduce`, the run that wrote `results/results.json` | 71.9 min | heavy: other jobs shared the machine, between about 8 and 150 |
| The same full profile again, written to a separate directory | 15.0 min | 2.1 at the start, rising to about 23 as other jobs started |
| `make budget-check` | 113.4 min | heavy, as in the first row (16.4 at the end) |

The second full run matched the committed `results/results.json` exactly (all 5880 method values), so the
results do not depend on load. The 15-minute run is the best available estimate of the reproduction time;
a fully idle machine was not available for the whole run.

## Results

<!-- results:start -->
Generated from `results/results.json`: 5 seeds, 400 training iterations per learned run, 4 batches of 64 evaluation episodes per cell. Values are mean ± 95% CI half-width across seeds. The run took 71.9 min on 8 worker processes (10-core macOS), 72 CPU-minutes in total; the 1-minute load average was 8.1 at the start and 17.5 at the end, with other jobs sharing the machine.

**Throughput (aircraft per 100 steps), `two_merges` (training layout)**

| Method | Intact | Link down 30% | + loss 50%, miss 10% | + loss 90%, miss 20% | + no broadcasts, miss 10% | + no broadcasts, miss 30% |
|---|---|---|---|---|---|---|
| FCFS (central) | 17.91 ± 0.05 | 14.86 ± 0.11 | 14.86 ± 0.11 | 14.86 ± 0.11 | 14.86 ± 0.11 | 14.86 ± 0.11 |
| FCFS + level-priority fallback (central) | 17.91 ± 0.05 | 17.93 ± 0.05 | 17.81 ± 0.04 | 17.74 ± 0.04 | 17.83 ± 0.02 | 17.66 ± 0.04 |
| Random access (local) | 16.94 ± 0.10 | 16.94 ± 0.10 | 16.84 ± 0.10 | 16.77 ± 0.08 | 16.84 ± 0.10 | 16.66 ± 0.13 |
| Approach priority (local) | 17.80 ± 0.06 | 17.80 ± 0.06 | 17.57 ± 0.04 | 17.31 ± 0.02 | 17.57 ± 0.04 | 17.08 ± 0.07 |
| Level priority (local + broadcast) | 17.94 ± 0.05 | 17.94 ± 0.05 | 17.43 ± 0.06 | 17.26 ± 0.04 | 17.57 ± 0.04 | 17.08 ± 0.07 |
| IPPO, sensing only | 15.13 ± 0.24 | 15.13 ± 0.24 | 15.10 ± 0.27 | 15.06 ± 0.24 | 15.10 ± 0.27 | 15.04 ± 0.11 |
| IPPO + broadcast | 15.42 ± 0.72 | 15.42 ± 0.72 | 14.89 ± 0.23 | 14.46 ± 0.26 | 14.29 ± 0.47 | 14.51 ± 0.31 |
| IPPO + broadcast, sampled actions | 15.36 ± 0.46 | 15.36 ± 0.46 | 15.00 ± 0.17 | 14.75 ± 0.19 | 14.63 ± 0.27 | 14.67 ± 0.12 |
| IPPO + broadcast + displacement transfers | 11.62 ± 1.65 | 11.62 ± 1.65 | 11.74 ± 1.81 | 11.72 ± 1.67 | 11.56 ± 1.73 | 11.66 ± 1.65 |
| IPPO + broadcast, trained on degraded information | 15.06 ± 0.37 | 15.06 ± 0.37 | 14.93 ± 0.07 | 14.80 ± 0.14 | 14.77 ± 0.15 | 14.83 ± 0.18 |

**Mean delay (steps), `two_merges` (training layout)**

| Method | Intact | Link down 30% | + loss 50%, miss 10% | + loss 90%, miss 20% | + no broadcasts, miss 10% | + no broadcasts, miss 30% |
|---|---|---|---|---|---|---|
| FCFS (central) | 4.01 ± 0.13 | 10.14 ± 0.64 | 10.14 ± 0.64 | 10.14 ± 0.64 | 10.14 ± 0.64 | 10.14 ± 0.64 |
| FCFS + level-priority fallback (central) | 4.01 ± 0.13 | 4.00 ± 0.13 | 4.21 ± 0.14 | 4.33 ± 0.14 | 4.17 ± 0.14 | 4.47 ± 0.16 |
| Random access (local) | 5.88 ± 0.16 | 5.88 ± 0.16 | 5.98 ± 0.14 | 6.11 ± 0.17 | 5.98 ± 0.14 | 6.25 ± 0.29 |
| Approach priority (local) | 4.06 ± 0.14 | 4.06 ± 0.14 | 4.55 ± 0.11 | 5.00 ± 0.16 | 4.55 ± 0.11 | 5.43 ± 0.20 |
| Level priority (local + broadcast) | 3.99 ± 0.13 | 3.99 ± 0.13 | 4.79 ± 0.17 | 5.06 ± 0.15 | 4.55 ± 0.11 | 5.43 ± 0.20 |
| IPPO, sensing only | 10.22 ± 0.29 | 10.22 ± 0.29 | 10.27 ± 0.21 | 10.23 ± 0.23 | 10.27 ± 0.21 | 10.24 ± 0.40 |
| IPPO + broadcast | 9.45 ± 1.35 | 9.45 ± 1.35 | 10.29 ± 0.58 | 10.94 ± 0.56 | 11.16 ± 0.71 | 10.87 ± 0.64 |
| IPPO + broadcast, sampled actions | 9.57 ± 0.92 | 9.57 ± 0.92 | 10.10 ± 0.37 | 10.51 ± 0.11 | 10.67 ± 0.32 | 10.49 ± 0.27 |
| IPPO + broadcast + displacement transfers | 17.51 ± 3.31 | 17.51 ± 3.31 | 17.24 ± 3.48 | 17.17 ± 3.38 | 17.31 ± 3.42 | 17.19 ± 3.33 |
| IPPO + broadcast, trained on degraded information | 10.03 ± 0.80 | 10.03 ± 0.80 | 10.24 ± 0.33 | 10.38 ± 0.41 | 10.45 ± 0.37 | 10.30 ± 0.36 |

**Violations per 100 aircraft, `two_merges` (training layout)**

| Method | Intact | Link down 30% | + loss 50%, miss 10% | + loss 90%, miss 20% | + no broadcasts, miss 10% | + no broadcasts, miss 30% |
|---|---|---|---|---|---|---|
| FCFS (central) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| FCFS + level-priority fallback (central) | 0.00 ± 0.00 | 0.00 ± 0.00 | 2.42 ± 0.28 | 4.14 ± 0.45 | 1.81 ± 0.30 | 6.15 ± 0.90 |
| Random access (local) | 19.66 ± 0.84 | 19.66 ± 0.84 | 22.02 ± 1.22 | 24.79 ± 0.75 | 22.02 ± 1.22 | 27.43 ± 1.79 |
| Approach priority (local) | 0.00 ± 0.00 | 0.00 ± 0.00 | 5.98 ± 0.73 | 12.34 ± 1.14 | 5.98 ± 0.73 | 18.05 ± 1.58 |
| Level priority (local + broadcast) | 0.00 ± 0.00 | 0.00 ± 0.00 | 9.52 ± 1.12 | 13.22 ± 0.99 | 5.98 ± 0.73 | 18.05 ± 1.58 |
| IPPO, sensing only | 52.88 ± 3.81 | 52.88 ± 3.81 | 54.38 ± 3.62 | 55.44 ± 3.47 | 54.38 ± 3.62 | 56.60 ± 3.45 |
| IPPO + broadcast | 42.68 ± 12.25 | 42.68 ± 12.25 | 54.17 ± 6.53 | 63.63 ± 4.95 | 65.20 ± 5.92 | 64.84 ± 5.43 |
| IPPO + broadcast, sampled actions | 43.70 ± 10.17 | 43.70 ± 10.17 | 52.71 ± 5.58 | 59.45 ± 3.44 | 60.53 ± 4.72 | 61.67 ± 4.23 |
| IPPO + broadcast + displacement transfers | 19.12 ± 8.63 | 19.12 ± 8.63 | 20.54 ± 5.82 | 21.31 ± 8.80 | 22.25 ± 10.17 | 22.15 ± 7.96 |
| IPPO + broadcast, trained on degraded information | 53.63 ± 3.67 | 53.63 ± 3.67 | 57.63 ± 4.09 | 59.79 ± 5.15 | 59.60 ± 5.38 | 60.25 ± 5.09 |

**Gini coefficient of delay, `two_merges` (training layout)**

| Method | Intact | Link down 30% | + loss 50%, miss 10% | + loss 90%, miss 20% | + no broadcasts, miss 10% | + no broadcasts, miss 30% |
|---|---|---|---|---|---|---|
| FCFS (central) | 0.52 ± 0.01 | 0.42 ± 0.01 | 0.42 ± 0.01 | 0.42 ± 0.01 | 0.42 ± 0.01 | 0.42 ± 0.01 |
| FCFS + level-priority fallback (central) | 0.52 ± 0.01 | 0.52 ± 0.01 | 0.53 ± 0.00 | 0.55 ± 0.01 | 0.54 ± 0.01 | 0.55 ± 0.01 |
| Random access (local) | 0.59 ± 0.01 | 0.59 ± 0.01 | 0.60 ± 0.01 | 0.60 ± 0.01 | 0.60 ± 0.01 | 0.60 ± 0.01 |
| Approach priority (local) | 0.60 ± 0.00 | 0.60 ± 0.00 | 0.61 ± 0.01 | 0.61 ± 0.01 | 0.61 ± 0.01 | 0.61 ± 0.01 |
| Level priority (local + broadcast) | 0.51 ± 0.01 | 0.51 ± 0.01 | 0.58 ± 0.00 | 0.61 ± 0.01 | 0.61 ± 0.01 | 0.61 ± 0.01 |
| IPPO, sensing only | 0.48 ± 0.01 | 0.48 ± 0.01 | 0.48 ± 0.01 | 0.48 ± 0.01 | 0.48 ± 0.01 | 0.49 ± 0.01 |
| IPPO + broadcast | 0.47 ± 0.02 | 0.47 ± 0.02 | 0.48 ± 0.01 | 0.48 ± 0.01 | 0.47 ± 0.01 | 0.48 ± 0.01 |
| IPPO + broadcast, sampled actions | 0.47 ± 0.02 | 0.47 ± 0.02 | 0.48 ± 0.01 | 0.48 ± 0.01 | 0.48 ± 0.01 | 0.49 ± 0.01 |
| IPPO + broadcast + displacement transfers | 0.22 ± 0.05 | 0.22 ± 0.05 | 0.23 ± 0.05 | 0.24 ± 0.05 | 0.24 ± 0.05 | 0.24 ± 0.06 |
| IPPO + broadcast, trained on degraded information | 0.48 ± 0.03 | 0.48 ± 0.03 | 0.48 ± 0.02 | 0.49 ± 0.01 | 0.48 ± 0.01 | 0.49 ± 0.00 |

**Throughput on layouts never seen in training**

| Method | single_merge, Intact | single_merge, no broadcasts, miss 10% | two_merges_stretched, Intact | two_merges_stretched, no broadcasts, miss 10% | three_merges, Intact | three_merges, no broadcasts, miss 10% |
|---|---|---|---|---|---|---|
| FCFS (central) | 18.05 ± 0.04 | 15.46 ± 0.13 | 16.69 ± 0.05 | 13.56 ± 0.17 | 17.20 ± 0.04 | 14.12 ± 0.14 |
| FCFS + level-priority fallback (central) | 18.05 ± 0.04 | 17.92 ± 0.08 | 16.69 ± 0.05 | 16.63 ± 0.04 | 17.20 ± 0.04 | 17.15 ± 0.04 |
| Random access (local) | 16.97 ± 0.11 | 16.90 ± 0.11 | 16.05 ± 0.16 | 16.01 ± 0.14 | 16.44 ± 0.08 | 16.40 ± 0.05 |
| Approach priority (local) | 17.76 ± 0.07 | 17.56 ± 0.11 | 16.63 ± 0.05 | 16.43 ± 0.06 | 17.12 ± 0.03 | 16.92 ± 0.07 |
| Level priority (local + broadcast) | 18.05 ± 0.06 | 17.56 ± 0.11 | 16.73 ± 0.03 | 16.43 ± 0.06 | 17.25 ± 0.04 | 16.92 ± 0.07 |
| IPPO, sensing only | 15.18 ± 0.31 | 15.25 ± 0.23 | 14.43 ± 0.32 | 14.32 ± 0.26 | 14.62 ± 0.37 | 14.60 ± 0.30 |
| IPPO + broadcast | 15.64 ± 0.74 | 14.53 ± 0.43 | 14.63 ± 0.60 | 13.73 ± 0.28 | 14.94 ± 0.63 | 14.02 ± 0.28 |
| IPPO + broadcast, sampled actions | 15.65 ± 0.39 | 14.99 ± 0.31 | 14.54 ± 0.34 | 14.03 ± 0.17 | 14.94 ± 0.43 | 14.34 ± 0.35 |
| IPPO + broadcast + displacement transfers | 12.37 ± 1.61 | 12.47 ± 1.55 | 10.74 ± 1.75 | 10.94 ± 1.79 | 10.85 ± 1.79 | 10.96 ± 2.09 |
| IPPO + broadcast, trained on degraded information | 15.35 ± 0.25 | 15.01 ± 0.17 | 14.38 ± 0.26 | 14.08 ± 0.19 | 14.71 ± 0.24 | 14.37 ± 0.20 |

**Learned minus the strongest decentralized baseline in each cell, paired by seed: throughput** (n.s.: the 95% CI includes zero; the baseline is picked per cell after the fact)

| Layout, condition | Strongest local baseline | IPPO, sensing only | IPPO + broadcast | IPPO + broadcast, sampled actions | IPPO + broadcast + displacement transfers | IPPO + broadcast, trained on degraded information |
|---|---|---|---|---|---|---|
| two_merges, Intact | Level priority (local + broadcast) | -2.80 ± 0.21 | -2.52 ± 0.73 | -2.58 ± 0.48 | -6.32 ± 1.66 | -2.88 ± 0.37 |
| two_merges, Link down 30% | Level priority (local + broadcast) | -2.80 ± 0.21 | -2.52 ± 0.73 | -2.58 ± 0.48 | -6.32 ± 1.66 | -2.88 ± 0.37 |
| two_merges, loss 50%, miss 10% | Approach priority (local) | -2.47 ± 0.26 | -2.68 ± 0.24 | -2.57 ± 0.17 | -5.83 ± 1.81 | -2.64 ± 0.07 |
| two_merges, loss 90%, miss 20% | Approach priority (local) | -2.25 ± 0.25 | -2.86 ± 0.26 | -2.56 ± 0.20 | -5.59 ± 1.69 | -2.51 ± 0.15 |
| two_merges, no broadcasts, miss 10% | Approach priority (local) | -2.47 ± 0.26 | -3.28 ± 0.49 | -2.94 ± 0.28 | -6.01 ± 1.73 | -2.80 ± 0.19 |
| two_merges, no broadcasts, miss 30% | Approach priority (local) | -2.04 ± 0.17 | -2.58 ± 0.34 | -2.42 ± 0.18 | -5.43 ± 1.65 | -2.26 ± 0.20 |
| single_merge, Intact | Level priority (local + broadcast) | -2.87 ± 0.28 | -2.41 ± 0.74 | -2.39 ± 0.40 | -5.68 ± 1.61 | -2.70 ± 0.24 |
| single_merge, no broadcasts, miss 10% | Approach priority (local) | -2.31 ± 0.31 | -3.03 ± 0.45 | -2.57 ± 0.32 | -5.09 ± 1.65 | -2.55 ± 0.07 |
| two_merges_stretched, Intact | Level priority (local + broadcast) | -2.30 ± 0.30 | -2.10 ± 0.62 | -2.20 ± 0.36 | -5.99 ± 1.76 | -2.35 ± 0.23 |
| two_merges_stretched, no broadcasts, miss 10% | Approach priority (local) | -2.11 ± 0.28 | -2.70 ± 0.27 | -2.39 ± 0.14 | -5.49 ± 1.83 | -2.35 ± 0.19 |
| three_merges, Intact | Level priority (local + broadcast) | -2.63 ± 0.34 | -2.30 ± 0.64 | -2.31 ± 0.43 | -6.40 ± 1.81 | -2.53 ± 0.24 |
| three_merges, no broadcasts, miss 10% | Approach priority (local) | -2.32 ± 0.32 | -2.89 ± 0.29 | -2.58 ± 0.34 | -5.96 ± 2.14 | -2.55 ± 0.20 |

**Learned minus the strongest decentralized baseline: mean delay**

| Layout, condition | Strongest local baseline | IPPO, sensing only | IPPO + broadcast | IPPO + broadcast, sampled actions | IPPO + broadcast + displacement transfers | IPPO + broadcast, trained on degraded information |
|---|---|---|---|---|---|---|
| two_merges, Intact | Level priority (local + broadcast) | +6.23 ± 0.30 | +5.46 ± 1.32 | +5.58 ± 0.90 | +13.51 ± 3.41 | +6.03 ± 0.84 |
| two_merges, Link down 30% | Level priority (local + broadcast) | +6.23 ± 0.30 | +5.46 ± 1.32 | +5.58 ± 0.90 | +13.51 ± 3.41 | +6.03 ± 0.84 |
| two_merges, loss 50%, miss 10% | Approach priority (local) | +5.71 ± 0.20 | +5.73 ± 0.56 | +5.55 ± 0.35 | +12.69 ± 3.52 | +5.68 ± 0.30 |
| two_merges, loss 90%, miss 20% | Approach priority (local) | +5.22 ± 0.19 | +5.93 ± 0.50 | +5.51 ± 0.11 | +12.17 ± 3.38 | +5.38 ± 0.32 |
| two_merges, no broadcasts, miss 10% | Approach priority (local) | +5.71 ± 0.20 | +6.61 ± 0.72 | +6.12 ± 0.34 | +12.75 ± 3.46 | +5.90 ± 0.38 |
| two_merges, no broadcasts, miss 30% | Approach priority (local) | +4.81 ± 0.29 | +5.43 ± 0.60 | +5.06 ± 0.17 | +11.76 ± 3.35 | +4.87 ± 0.28 |
| single_merge, Intact | Level priority (local + broadcast) | +6.37 ± 0.34 | +5.26 ± 1.57 | +5.21 ± 0.80 | +13.40 ± 3.35 | +5.88 ± 0.70 |
| single_merge, no broadcasts, miss 10% | Approach priority (local) | +5.63 ± 0.26 | +6.64 ± 0.76 | +5.81 ± 0.43 | +12.37 ± 3.37 | +5.71 ± 0.28 |
| two_merges_stretched, Intact | Level priority (local + broadcast) | +6.46 ± 0.42 | +5.78 ± 1.23 | +5.93 ± 0.76 | +14.75 ± 3.54 | +6.20 ± 0.77 |
| two_merges_stretched, no broadcasts, miss 10% | Approach priority (local) | +5.98 ± 0.39 | +6.67 ± 0.46 | +6.17 ± 0.26 | +13.72 ± 3.92 | +6.12 ± 0.29 |
| three_merges, Intact | Level priority (local + broadcast) | +6.92 ± 0.47 | +6.14 ± 1.28 | +6.21 ± 0.83 | +14.99 ± 3.67 | +6.60 ± 0.80 |
| three_merges, no broadcasts, miss 10% | Approach priority (local) | +6.40 ± 0.32 | +7.18 ± 0.47 | +6.66 ± 0.40 | +14.17 ± 4.09 | +6.65 ± 0.28 |
<!-- results:end -->

### What the numbers show

- **Taking the central link away matters.** With the link down 30% of the time in bursts, FCFS falls from
  17.91 ± 0.05 to 14.86 ± 0.11 aircraft per 100 steps and its mean delay rises from 4.01 ± 0.13 to 10.14 ± 0.64
  steps. A scheduler that cannot be reached is a real failure mode in this model.
- **But a hand-written decentralized rule covers it.** Level priority (most delayed goes first over the 3-bit
  broadcast, ties by approach) matches FCFS with intact information (17.94 ± 0.05, no violations), and FCFS with
  level priority as its fallback keeps 17.66-17.93 in every condition. As broadcasts and detections degrade, the
  priority rules start to collide (approach priority reaches 18.05 ± 1.58 violations per 100 aircraft with no
  broadcasts and 30% missed detections) but keep throughput above 17.0.
- **Learning loses everywhere, by a wide margin.** In all 12 cells, every learned variant has lower throughput
  than the strongest decentralized baseline, with every 95% interval excluding zero: by 2.0 to 3.3 aircraft per
  100 steps for the four variants without transfers, and 4.8 to 7.2 more steps of mean delay. Those variants
  leave 43-65 violations per 100 aircraft, against 0-18 for the two priority rules and 20-27 for random access.
- **What learning does do: it degrades less, because it relied on less.** The sensing-only policy loses
  0.09 ± 0.14 throughput between intact information and the worst condition; it never coordinated through
  broadcasts in the first place. With the link down, no learned variant is distinguishable from FCFS without a
  fallback (for example sensing-only IPPO minus FCFS: +0.27 ± 0.34 throughput, +0.08 ± 0.53 mean delay). That is
  the only comparison in which learning is not clearly behind, and it is against a baseline nobody would deploy.
- **Training on degraded information helped only slightly.** Against the intact-trained broadcast policy, the
  randomized-training variant gained 0.48 ± 0.44 throughput with no broadcasts and 10% missed detections, and
  showed no clear difference with intact information (-0.36 ± 0.96).
- **Greedy and sampled evaluation are equivalent here** (-0.05 ± 0.32 throughput, sampled minus greedy, intact).
- **On this network the displacement rule buys equality by slowing everyone down.** Against the broadcast policy it
  lowers Gini by 0.25 ± 0.06, but throughput falls by 3.80 ± 2.01 and P95 delay rises by 5.09 ± 4.24 steps. On the
  single merge (below) it cost no measurable throughput; with two gates it does. Gini is scale-invariant, so the low
  value here reflects uniformly long delays.
- **Transfer to unseen layouts shows no extra penalty, but from a weak start.** On the single merge, the stretched
  two-merge layout and the three-gate chain, the gap to the strongest decentralized baseline (-2.1 to -3.0 throughput
  for the variants without transfers) is about the same as on the training layout. The baselines also transfer: they
  have no parameters.

### Why learning loses

- **PPO settles on a poor equilibrium of the gate game.** Training curves of the variants without transfers flatten
  at about 83% of aircraft served and 45-55 violations per 100 aircraft after about 100 of 400 iterations. The
  policies cause gate conflicts and losses of separation far more often than any priority rule, although the
  observation contains the exact go condition of level priority (feature 15) and of approach priority (feature 10).
  The information is there; independent learners do not find the convention that uses it.
- **The training budget is part of it, but not all of it.** `make budget-check` retrained the broadcast policy for
  1000 iterations instead of 400 on the same seeds (`results/budget_check.json`). With intact information it reached
  16.37 ± 0.70 aircraft per 100 steps and 14.54 ± 7.02 violations per 100 aircraft (400 iterations: 15.42 ± 0.72 and
  42.68 ± 12.25), and some training curves were still rising at the end. It still trailed level priority by
  1.57 ± 0.72 throughput and 4.23 ± 1.45 steps of mean delay, and with no broadcasts and 10% missed detections it
  trailed approach priority by 2.12 ± 0.45. Against random access, the weakest rule, it was not distinguishable on
  throughput (-0.57 ± 0.72) with intact information.
- **The rules are strong because the problem is easy for rules.** Every aircraft ready at a gate is within about 2 km
  of every other, so with intact sensing a fixed right-of-way rule is already collision-free. Learning would need an
  environment where no simple convention is good: for example demand that varies so a fixed priority starves an
  approach, objectives that differ between operators, or interactions between gates that a local rule cannot see.

![Metrics as information degrades](results/figures/degradation.png)

## Earlier study: single merge

Rounds one and two used one merge gate, intact information and only central baselines. Their results, the
diagnosis and figures are archived in [`results/single_merge/`](results/single_merge/) and reproduce from tag
`single-merge-v2` (the observation vector has changed since, so the current code gives different numbers).
Values are mean ± 95% CI over seeds 0-4, 600 training iterations.

- A 5-bit broadcast of delay level was a coordination device rather than a fairness device: against selfish IPPO
  it added 1.43 ± 0.24 aircraft per 100 steps and removed 30.0 ± 12.4 violations per 100 aircraft, with no change
  in the Gini coefficient of delay (-0.001 ± 0.028).
- The original gap-scaled transfer rule at `w=1` gave no clear fairness gain (Gini -0.046 ± 0.049 against the
  broadcast alone); `w=2` cut Gini by 27.0% ± 11.9% at a throughput cost of 4.7% ± 4.2%.
- Gate diagnostics on development seeds 100-102 showed the broadcast had selected a "less delayed goes first"
  convention, and that only 31% ± 7% of gap-rule payments reached aircraft that could have used the slot.
  The displacement rule, chosen there, reversed the convention and lowered Gini by 0.103 ± 0.067 against the
  broadcast alone on the reported seeds, with no measured throughput change (+0.08 ± 0.21).
- Central FCFS beat every learned policy: 0.83 ± 0.25 more aircraft per 100 steps and 3.32 ± 0.91 steps less mean
  delay than the displacement rule. That result motivated the current study.

## Limitations

- The simulator is stylized: discrete time, fixed layouts of at most three gates, no wind, and parameters that
  are not calibrated to real Advanced Air Mobility operations. Degradation draws are independent per step and per
  pair; real outages are correlated in space.
- Broadcasts are assumed honest. An aircraft that misreports its delay is not modelled, and transfers exist only as
  training reward.
- Policies are feed-forward with no memory, have no centralized critic, and share one hyperparameter configuration.
- Five seeds give wide intervals, and many comparisons are reported without a multiple-testing correction. The
  strongest decentralized baseline is picked per cell after the fact, which favours the baselines.
- The training range for the randomized-degradation variant and the choice of greedy evaluation were informed by a
  single-seed pilot on seed 0, which is also a reported seed.
