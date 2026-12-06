# fair-corridors

Merge access to a shared air corridor, studied as a sequential social dilemma. Aircraft on
several inbound branches compete for one capacity-limited gate. This repository measures what
it costs in throughput to make the resulting delays more equal (the price of fairness), and
whether a low-bandwidth decentralized mechanism can reduce that inequality.

## Problem

Each aircraft controls only its own speed and sees only nearby traffic. Entering the corridor
requires a minimum headway since the last entry and a free corridor slot. If two aircraft push
at once, both fly a go-around, so pushing pays only when the other yields: the stage game at the
gate has the structure of Chicken (asserted in `tests/test_env.py`). Hovering drains the battery,
so an aircraft that keeps yielding eventually has to divert.

## Approach

- **Environment** (`fair_corridors/env.py`): vectorized NumPy simulation with three branches of
  unequal length and demand, in-trail separation, gate headway, corridor capacity, partial
  observability and battery reserve.
- **Learning** (`fair_corridors/ppo.py`): independent PPO with a shared actor and critic, written
  directly in PyTorch. GAE is computed over each aircraft's own decision steps, because an aircraft
  on a go-around does not act.
- **Mechanism** (`fair_corridors/fairness.py`): each aircraft broadcasts 5 bits per step to neighbours
  in radio range (3-bit delay level, ready flag, merged flag). An aircraft that merges ahead of more
  delayed aircraft pays them a reward transfer scaled by a fairness weight `w`. Transfers are pairwise
  and sum to zero, so the team's total reward is unchanged. Two payment rules are compared:
  - *gap rule* (original): pay every radio neighbour in proportion to the delay-level gap, averaged over
    all neighbours;
  - *displacement rule* (headline): pay a flat 1 (the merge reward), split among the aircraft that were
    ready at the gate and more delayed, so at `w=1` jumping the queue is worth nothing.
- **Baselines**: selfish IPPO, IPPO with a shared team reward, the signal with `w=0`, and two
  centrally sequenced heuristics with full state: first-come-first-served and lowest battery first.

Policies train at 12 aircraft and demand 1.0 (arrivals at corridor capacity). They are then evaluated
at 8, 12, 18 and 24 aircraft and demand 0.7, 1.0 and 1.3 on held-out scenarios. Every method sees the same
scenarios for a given seed. Delay of an aircraft that is never served is censored at the horizon.
The weight `w=1` and the displacement rule were both chosen on development seeds 100-102 (see
[Diagnosis](#diagnosis-why-the-gap-rule-did-not-work)); reported seeds are 0-4.

## How to run

Requires Python 3.12 (override with `make PYTHON=...`). Each target creates `.venv` on first use and
runs on CPU only.

```
make test       # unit tests
make smoke      # 2 seeds, 4 iterations, writes results/smoke/ (about 1 minute)
make reproduce  # 5 seeds, writes results/results.json, results/figures/ and the tables below
make diagnostics  # gate-behaviour diagnostics on development seeds, writes results/diagnostics.json
make repro-check  # runs the smoke profile twice (1 and 2 workers) and checks the results match exactly
```

Learned runs use one thread, deterministic PyTorch kernels and per-run seeds for NumPy and PyTorch, so a
repeat run on the same machine gives identical numbers. This was checked directly: rerunning the full
profile reproduced every method shared with the previous run (all metrics, seeds and learning curves) with
zero differences, and CI repeats the smoke profile on Linux and compares the two results files. Results on a
different CPU or library build may differ in the last digits.

## Results

<!-- results:start -->
Generated from `results/results.json`: 5 seeds, 600 training iterations per run, values are mean ± 95% CI half-width across seeds. Full run took 54.5 min on 8 worker processes (10-core macOS).

**Training traffic (12 aircraft, demand 1.0)**

| Method | Throughput /100 steps | Served | Mean delay | P95 delay | Gini | Violations /100 aircraft | Diverted |
|---|---|---|---|---|---|---|---|
| FCFS (central) | 18.051 ± 0.015 | 0.993 ± 0.001 | 3.904 ± 0.103 | 9.821 ± 0.210 | 0.527 ± 0.006 | 0.000 ± 0.000 | 0.001 ± 0.000 |
| Lowest battery first (central) | 18.061 ± 0.017 | 0.993 ± 0.001 | 3.899 ± 0.103 | 10.077 ± 0.204 | 0.549 ± 0.005 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Selfish IPPO | 15.719 ± 0.085 | 0.865 ± 0.005 | 9.160 ± 0.250 | 25.368 ± 0.775 | 0.532 ± 0.043 | 35.199 ± 11.365 | 0.057 ± 0.008 |
| Team-reward IPPO | 15.132 ± 0.127 | 0.832 ± 0.007 | 10.137 ± 0.390 | 26.675 ± 0.564 | 0.479 ± 0.020 | 26.699 ± 1.753 | 0.054 ± 0.003 |
| Signal only (w=0) | 17.144 ± 0.193 | 0.943 ± 0.011 | 6.513 ± 0.577 | 17.654 ± 1.155 | 0.531 ± 0.033 | 5.150 ± 1.499 | 0.025 ± 0.006 |
| Signal + gap transfers (w=1, original rule) | 17.132 ± 0.149 | 0.942 ± 0.008 | 7.097 ± 0.417 | 17.586 ± 0.733 | 0.485 ± 0.025 | 3.050 ± 0.604 | 0.019 ± 0.005 |
| **Signal + displacement transfers (w=1)** | 17.225 ± 0.249 | 0.947 ± 0.014 | 7.223 ± 0.984 | 16.288 ± 1.433 | 0.428 ± 0.044 | 5.869 ± 1.247 | 0.014 ± 0.005 |

**Signal + displacement transfers minus each baseline, paired by seed** (n.s.: the 95% CI includes zero)

| Baseline | Throughput /100 steps | Mean delay | P95 delay | Gini | Violations /100 aircraft |
|---|---|---|---|---|---|
| Selfish IPPO | +1.506 ± 0.302 | -1.937 ± 1.025 | -9.081 ± 1.089 | -0.104 ± 0.064 | -29.329 ± 10.432 |
| Team-reward IPPO | +2.093 ± 0.258 | -2.914 ± 0.866 | -10.387 ± 1.331 | -0.051 ± 0.042 | -20.830 ± 2.876 |
| Signal only (w=0) | +0.081 ± 0.208 (n.s.) | +0.710 ± 1.185 (n.s.) | -1.366 ± 1.664 (n.s.) | -0.103 ± 0.067 | +0.719 ± 2.371 (n.s.) |
| Signal + gap transfers (w=1, original rule) | +0.092 ± 0.299 (n.s.) | +0.126 ± 1.032 (n.s.) | -1.298 ± 1.900 (n.s.) | -0.056 ± 0.042 | +2.819 ± 1.383 |
| FCFS (central) | -0.826 ± 0.247 | +3.320 ± 0.913 | +6.466 ± 1.286 | -0.099 ± 0.040 | +5.869 ± 1.247 |
| Lowest battery first (central) | -0.836 ± 0.249 | +3.325 ± 0.911 | +6.211 ± 1.293 | -0.121 ± 0.041 | +5.869 ± 1.247 |

**Fairness-weight sweep, original gap rule (price of fairness is relative to w=0)**

| Fairness weight | Throughput /100 steps | Gini | Price of fairness | Gini reduction |
|---|---|---|---|---|
| 0 | 17.144 ± 0.193 | 0.531 ± 0.033 | +0.00% ± 0.00 | +0.00% ± 0.00 |
| 0.5 | 17.009 ± 0.338 | 0.505 ± 0.070 | +0.79% ± 1.12 | +4.70% ± 13.20 |
| 1 | 17.132 ± 0.149 | 0.485 ± 0.025 | +0.06% ± 1.23 | +8.49% ± 8.94 |
| 2 | 16.328 ± 0.586 | 0.387 ± 0.054 | +4.74% ± 4.25 | +26.98% ± 11.92 |
| 4 | 12.801 ± 1.431 | 0.279 ± 0.060 | +25.32% ± 8.43 | +46.96% ± 14.33 |

**Held-out traffic**

| Aircraft / demand | Served: selfish | Served: gap rule | Served: displacement rule | Served: FCFS | Gini: selfish | Gini: gap rule | Gini: displacement rule | Gini: FCFS |
|---|---|---|---|---|---|---|---|---|
| 8 / 0.7 | 0.962 ± 0.006 | 0.989 ± 0.004 | 0.991 ± 0.001 | 1.000 ± 0.000 | 0.567 ± 0.089 | 0.531 ± 0.039 | 0.490 ± 0.087 | 0.659 ± 0.006 |
| 8 / 1 | 0.903 ± 0.009 | 0.965 ± 0.010 | 0.968 ± 0.011 | 0.998 ± 0.001 | 0.522 ± 0.059 | 0.481 ± 0.026 | 0.436 ± 0.053 | 0.558 ± 0.007 |
| 8 / 1.3 | 0.830 ± 0.008 | 0.917 ± 0.013 | 0.922 ± 0.019 | 0.990 ± 0.003 | 0.489 ± 0.045 | 0.456 ± 0.022 | 0.405 ± 0.042 | 0.494 ± 0.006 |
| 12 / 0.7 | 0.950 ± 0.004 | 0.985 ± 0.003 | 0.988 ± 0.004 | 0.999 ± 0.001 | 0.597 ± 0.077 | 0.542 ± 0.035 | 0.502 ± 0.074 | 0.658 ± 0.005 |
| 12 / 1 (train) | 0.865 ± 0.005 | 0.942 ± 0.008 | 0.947 ± 0.014 | 0.993 ± 0.001 | 0.532 ± 0.043 | 0.485 ± 0.025 | 0.428 ± 0.044 | 0.527 ± 0.006 |
| 12 / 1.3 | 0.753 ± 0.006 | 0.840 ± 0.018 | 0.847 ± 0.026 | 0.959 ± 0.003 | 0.479 ± 0.034 | 0.443 ± 0.020 | 0.384 ± 0.033 | 0.455 ± 0.003 |
| 18 / 0.7 | 0.938 ± 0.007 | 0.979 ± 0.006 | 0.984 ± 0.005 | 0.998 ± 0.001 | 0.625 ± 0.064 | 0.559 ± 0.032 | 0.517 ± 0.061 | 0.655 ± 0.005 |
| 18 / 1 | 0.824 ± 0.006 | 0.915 ± 0.012 | 0.924 ± 0.016 | 0.981 ± 0.003 | 0.547 ± 0.039 | 0.492 ± 0.023 | 0.429 ± 0.032 | 0.510 ± 0.008 |
| 18 / 1.3 | 0.702 ± 0.011 | 0.787 ± 0.019 | 0.799 ± 0.022 | 0.901 ± 0.002 | 0.484 ± 0.026 | 0.445 ± 0.020 | 0.381 ± 0.025 | 0.443 ± 0.005 |
| 24 / 0.7 | 0.932 ± 0.007 | 0.979 ± 0.005 | 0.983 ± 0.003 | 0.998 ± 0.000 | 0.654 ± 0.060 | 0.575 ± 0.028 | 0.530 ± 0.056 | 0.657 ± 0.004 |
| 24 / 1 | 0.806 ± 0.009 | 0.900 ± 0.015 | 0.910 ± 0.019 | 0.973 ± 0.002 | 0.569 ± 0.035 | 0.506 ± 0.022 | 0.441 ± 0.030 | 0.511 ± 0.005 |
| 24 / 1.3 | 0.672 ± 0.009 | 0.755 ± 0.018 | 0.769 ± 0.022 | 0.860 ± 0.001 | 0.496 ± 0.024 | 0.453 ± 0.019 | 0.386 ± 0.023 | 0.450 ± 0.004 |
<!-- results:end -->

![Throughput against delay inequality](results/figures/pareto_front.png)

![Metrics by method](results/figures/method_comparison.png)

![Held-out traffic](results/figures/generalization.png)

### What the numbers show

- **The signal does most of the coordination work, and it is not a fairness effect.** Against selfish IPPO,
  the signal alone (`w=0`) adds 1.43 ± 0.24 aircraft per 100 steps and removes 30.0 ± 12.4 violations per 100
  aircraft, but leaves the Gini coefficient unchanged (-0.001 ± 0.028).
- **The original gap rule at `w=1` gave no clear fairness gain.** Gini fell by 0.046 ± 0.049 against the
  signal alone, an interval that includes zero. Only larger weights bought equality, with throughput:
  `w=2` reduced Gini by 27.0% ± 11.9% at a price of fairness of 4.7% ± 4.2%.
- **The displacement rule reduces inequality at no measured throughput cost.** On the reported seeds, against
  the signal alone, it lowers Gini by 0.103 ± 0.067 with a throughput change of +0.08 ± 0.21 (n.s.). Against the
  gap rule at the same weight it lowers Gini by 0.056 ± 0.042. Its mean Gini is lower than the gap rule's in all
  12 traffic conditions, with intervals excluding zero in 7 of them. P95 delay falls by 1.37 ± 1.66 steps against
  the signal alone, which is not significant. Violations are 2.82 ± 1.38 per 100 aircraft higher than under the gap rule.
- **The centralized heuristics remain better overall.** FCFS beats the displacement rule by 0.83 ± 0.25 aircraft
  per 100 steps, 3.32 ± 0.91 steps of mean delay and 6.47 ± 1.29 steps of P95 delay, with no violations. The
  learned policy's lower Gini (by 0.099 ± 0.040) comes with higher absolute delays. Gini is scale-invariant, so
  a lower value does not mean aircraft are better off.
- **Team reward did not help throughput.** It reached 15.13 ± 0.13 aircraft per 100 steps against 15.72 ± 0.09 for
  selfish IPPO, with a Gini coefficient of 0.479 ± 0.020 against 0.532 ± 0.043.
- **Held-out traffic.** Served fractions under the two transfer rules are within noise of each other in all 12
  conditions. Both degrade with scale: at 24 aircraft and demand 1.3 the displacement rule served 76.9% of aircraft
  against 86.0% for FCFS.

### Diagnosis: why the gap rule did not work

`fair_corridors/diagnostics.py` trains each variant on development seeds 100-102 and records, at every step
where a ready aircraft faces an open gate and another ready aircraft in radio range, whether it pushes. Results
are in `results/diagnostics.json` (mean ± 95% CI over 3 seeds).

| Variant (dev seeds) | Push rate, a more delayed contender is waiting | Push rate, otherwise | Gini |
|---|---|---|---|
| Signal only (w=0) | 0.362 ± 0.279 | 0.059 ± 0.138 | 0.528 ± 0.114 |
| Gap rule, w=1 | 0.329 ± 1.003 | 0.050 ± 0.102 | 0.462 ± 0.077 |
| Gap rule paid to gate contenders only, w=1 | 0.246 ± 0.494 | 0.048 ± 0.095 | 0.501 ± 0.135 |
| Displacement rule, w=1 | 0.006 ± 0.022 | 0.252 ± 0.297 | 0.430 ± 0.045 |

- **The signal selects an unfair convention.** With the signal alone, an aircraft is more likely to push when a
  more delayed aircraft is waiting than when none is (on every development seed). The delay level breaks the
  symmetry of the Chicken game, but the learned tie-break lets the less delayed aircraft go first. Either convention
  resolves the conflict equally well for throughput, so nothing in the selfish reward favours the fair one.
- **The gap rule is too weak and mostly misdirected to move that convention.** Only 31% ± 7% of its payments went
  to aircraft that were ready at the gate; the rest went to aircraft that could not have used the slot, so most
  of the payment is not tied to the decision it is meant to discourage. A paying merge cost 0.18 ± 0.03, against a
  merge reward of 1. Switching to yielding is also costly while others keep the old convention, since both may wait.
- **Two changes were tried.** Restricting the gap rule to gate contenders (change 1) did not help on development seeds,
  and was dropped. The displacement rule (change 2) makes overtaking a more delayed contender worth zero at `w=1`
  regardless of the level gap. It reversed the convention: aircraft almost never push past a more delayed contender,
  and fewer than 1% of merges end up paying anything. It was then evaluated once on the reported seeds, as above.

## Limitations

- The simulator is stylized: one merge point, discrete time, fixed geometry, no wind, and parameters that are not
  calibrated to real Advanced Air Mobility operations.
- The heuristics use full state and central sequencing, so they are a reference point and not a like-for-like
  decentralized competitor.
- Broadcasts are assumed honest. An aircraft that misreports its delay to collect transfers is not modelled, and
  transfers exist only as training reward, with no settlement mechanism at deployment. The displacement rule hands
  a whole merge reward to waiting aircraft, which would make misreporting more attractive than under the gap rule.
- The displacement rule was tested at `w=1` only, and the push-rate diagnostics cover 3 development seeds.
- Policies are feed-forward with no memory, and the team-reward baseline has no centralized critic. Baselines
  share one hyperparameter configuration and were not tuned individually.
- Five seeds give wide intervals, and the fixed `w=1` and the displacement rule were chosen on three development seeds.
  Many comparisons are reported without a multiple-testing correction.
- Generalization covers aircraft count and demand only. Branch geometry and capacity match training.
- The full run took 54.5 minutes while other heavy jobs were running on the same machine (load average 20-40 on 10
  cores). An earlier run with the same number of training jobs took 23.9 minutes under lighter load. Its duration on an
  idle laptop has not been measured.
