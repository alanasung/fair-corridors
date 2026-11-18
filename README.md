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
  delayed neighbours pays them a reward transfer proportional to the level gap, scaled by a fairness
  weight `w`. Transfers are pairwise and sum to zero, so the team's total reward is unchanged.
- **Baselines**: selfish IPPO, IPPO with a shared team reward, the signal with `w=0`, and two
  centrally sequenced heuristics with full state: first-come-first-served and lowest battery first.

Policies train at 12 aircraft and demand 1.0 (arrivals at corridor capacity). They are then evaluated
at 8, 12, 18 and 24 aircraft and demand 0.7, 1.0 and 1.3 on held-out scenarios. Every method sees the same
scenarios for a given seed. Delay of an aircraft that is never served is censored at the horizon.
The headline weight `w=1` was fixed on development seeds 100-102; reported seeds are 0-4.

## How to run

Requires Python 3.12 (override with `make PYTHON=...`). Each target creates `.venv` on first use and
runs on CPU only.

```
make test       # unit tests
make smoke      # 2 seeds, 4 iterations, writes results/smoke/ (about 1 minute)
make reproduce  # 5 seeds, writes results/results.json, results/figures/ and the tables below
```

## Results

<!-- results:start -->
Generated from `results/results.json`: 5 seeds, 600 training iterations per run, values are mean ± 95% CI half-width across seeds. Full run took 23.9 min on 8 worker processes (10-core macOS).

**Training traffic (12 aircraft, demand 1.0)**

| Method | Throughput /100 steps | Served | Mean delay | P95 delay | Gini | Violations /100 aircraft | Diverted |
|---|---|---|---|---|---|---|---|
| FCFS (central) | 18.051 ± 0.015 | 0.993 ± 0.001 | 3.904 ± 0.103 | 9.821 ± 0.210 | 0.527 ± 0.006 | 0.000 ± 0.000 | 0.001 ± 0.000 |
| Lowest battery first (central) | 18.061 ± 0.017 | 0.993 ± 0.001 | 3.899 ± 0.103 | 10.077 ± 0.204 | 0.549 ± 0.005 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Selfish IPPO | 15.719 ± 0.085 | 0.865 ± 0.005 | 9.160 ± 0.250 | 25.368 ± 0.775 | 0.532 ± 0.043 | 35.199 ± 11.365 | 0.057 ± 0.008 |
| Team-reward IPPO | 15.132 ± 0.127 | 0.832 ± 0.007 | 10.137 ± 0.390 | 26.675 ± 0.564 | 0.479 ± 0.020 | 26.699 ± 1.753 | 0.054 ± 0.003 |
| Signal only (w=0) | 17.144 ± 0.193 | 0.943 ± 0.011 | 6.513 ± 0.577 | 17.654 ± 1.155 | 0.531 ± 0.033 | 5.150 ± 1.499 | 0.025 ± 0.006 |
| **Signal + transfers (w=1)** | 17.132 ± 0.149 | 0.942 ± 0.008 | 7.097 ± 0.417 | 17.586 ± 0.733 | 0.485 ± 0.025 | 3.050 ± 0.604 | 0.019 ± 0.005 |

**Signal + transfers minus each baseline, paired by seed** (n.s.: the 95% CI includes zero)

| Baseline | Throughput /100 steps | Mean delay | P95 delay | Gini | Violations /100 aircraft |
|---|---|---|---|---|---|
| Selfish IPPO | +1.414 ± 0.098 | -2.063 ± 0.424 | -7.783 ± 1.182 | -0.048 ± 0.062 (n.s.) | -32.148 ± 11.622 |
| Team-reward IPPO | +2.000 ± 0.149 | -3.040 ± 0.321 | -9.089 ± 1.207 | +0.006 ± 0.009 (n.s.) | -23.649 ± 2.096 |
| Signal only (w=0) | -0.011 ± 0.213 (n.s.) | +0.584 ± 0.786 (n.s.) | -0.068 ± 1.602 (n.s.) | -0.046 ± 0.049 (n.s.) | -2.100 ± 1.660 |
| FCFS (central) | -0.919 ± 0.143 | +3.194 ± 0.425 | +7.765 ± 0.866 | -0.043 ± 0.024 | +3.050 ± 0.604 |
| Lowest battery first (central) | -0.929 ± 0.145 | +3.199 ± 0.426 | +7.509 ± 0.899 | -0.064 ± 0.023 | +3.050 ± 0.604 |

**Fairness-weight sweep (price of fairness is relative to w=0)**

| Fairness weight | Throughput /100 steps | Gini | Price of fairness | Gini reduction |
|---|---|---|---|---|
| 0 | 17.144 ± 0.193 | 0.531 ± 0.033 | +0.00% ± 0.00 | +0.00% ± 0.00 |
| 0.25 | 17.040 ± 0.366 | 0.507 ± 0.034 | +0.61% ± 1.90 | +4.42% ± 1.77 |
| 0.5 | 17.009 ± 0.338 | 0.505 ± 0.070 | +0.79% ± 1.12 | +4.70% ± 13.20 |
| 1 | 17.132 ± 0.149 | 0.485 ± 0.025 | +0.06% ± 1.23 | +8.49% ± 8.94 |
| 2 | 16.328 ± 0.586 | 0.387 ± 0.054 | +4.74% ± 4.25 | +26.98% ± 11.92 |
| 4 | 12.801 ± 1.431 | 0.279 ± 0.060 | +25.32% ± 8.43 | +46.96% ± 14.33 |

**Held-out traffic**

| Aircraft / demand | Served: selfish | Served: signal + transfers | Served: FCFS | Gini: selfish | Gini: signal + transfers | Gini: FCFS |
|---|---|---|---|---|---|---|
| 8 / 0.7 | 0.962 ± 0.006 | 0.989 ± 0.004 | 1.000 ± 0.000 | 0.567 ± 0.089 | 0.531 ± 0.039 | 0.659 ± 0.006 |
| 8 / 1 | 0.903 ± 0.009 | 0.965 ± 0.010 | 0.998 ± 0.001 | 0.522 ± 0.059 | 0.481 ± 0.026 | 0.558 ± 0.007 |
| 8 / 1.3 | 0.830 ± 0.008 | 0.917 ± 0.013 | 0.990 ± 0.003 | 0.489 ± 0.045 | 0.456 ± 0.022 | 0.494 ± 0.006 |
| 12 / 0.7 | 0.950 ± 0.004 | 0.985 ± 0.003 | 0.999 ± 0.001 | 0.597 ± 0.077 | 0.542 ± 0.035 | 0.658 ± 0.005 |
| 12 / 1 (train) | 0.865 ± 0.005 | 0.942 ± 0.008 | 0.993 ± 0.001 | 0.532 ± 0.043 | 0.485 ± 0.025 | 0.527 ± 0.006 |
| 12 / 1.3 | 0.753 ± 0.006 | 0.840 ± 0.018 | 0.959 ± 0.003 | 0.479 ± 0.034 | 0.443 ± 0.020 | 0.455 ± 0.003 |
| 18 / 0.7 | 0.938 ± 0.007 | 0.979 ± 0.006 | 0.998 ± 0.001 | 0.625 ± 0.064 | 0.559 ± 0.032 | 0.655 ± 0.005 |
| 18 / 1 | 0.824 ± 0.006 | 0.915 ± 0.012 | 0.981 ± 0.003 | 0.547 ± 0.039 | 0.492 ± 0.023 | 0.510 ± 0.008 |
| 18 / 1.3 | 0.702 ± 0.011 | 0.787 ± 0.019 | 0.901 ± 0.002 | 0.484 ± 0.026 | 0.445 ± 0.020 | 0.443 ± 0.005 |
| 24 / 0.7 | 0.932 ± 0.007 | 0.979 ± 0.005 | 0.998 ± 0.000 | 0.654 ± 0.060 | 0.575 ± 0.028 | 0.657 ± 0.004 |
| 24 / 1 | 0.806 ± 0.009 | 0.900 ± 0.015 | 0.973 ± 0.002 | 0.569 ± 0.035 | 0.506 ± 0.022 | 0.511 ± 0.005 |
| 24 / 1.3 | 0.672 ± 0.009 | 0.755 ± 0.018 | 0.860 ± 0.001 | 0.496 ± 0.024 | 0.453 ± 0.019 | 0.450 ± 0.004 |
<!-- results:end -->

![Throughput against delay inequality](results/figures/pareto_front.png)

![Metrics by method](results/figures/method_comparison.png)

![Held-out traffic](results/figures/generalization.png)

### What the numbers show

- **The signal does most of the work, and it is not a fairness effect.** Against selfish IPPO, the signal
  alone (`w=0`) adds 1.43 ± 0.24 aircraft per 100 steps and removes 30.0 ± 12.4 violations per 100 aircraft,
  but leaves the Gini coefficient unchanged (-0.001 ± 0.028). The delay level acts as a tie-breaker at the gate.
- **At `w=1` the transfers do not produce a statistically clear fairness gain.** Gini falls by 0.046 ± 0.049
  against the signal alone, an interval that includes zero. The mean Gini is lower in all 12 traffic conditions,
  but the interval excludes zero in only 2 of them. Violations do fall, by 2.10 ± 1.66 per 100 aircraft.
- **Larger weights buy equality with throughput.** `w=2` reduces Gini by 27.0% ± 11.9% at a price of fairness of
  4.7% ± 4.2%. `w=4` reduces it by 47.0% ± 14.3% at a price of 25.3% ± 8.4%.
- **The centralized heuristics remain better overall.** FCFS beats the headline policy by 0.92 ± 0.14 aircraft per
  100 steps, 3.19 ± 0.43 steps of mean delay and 7.76 ± 0.87 steps of 95th percentile delay, with no violations. The
  headline policy has a lower Gini than FCFS (by 0.043 ± 0.024) while delaying aircraft more in absolute terms. Gini
  is scale-invariant, so a lower value here does not mean aircraft are better off.
- **Team reward did not help throughput.** It reached 15.13 ± 0.13 aircraft per 100 steps against 15.72 ± 0.09 for
  selfish IPPO, with a Gini coefficient of 0.479 ± 0.020 against 0.532 ± 0.043.
- **Held-out traffic.** Relative to selfish IPPO, the headline policy served more aircraft and had fewer violations in
  all 12 conditions, each with an interval excluding zero. Performance still degrades with scale: at 24 aircraft and
  demand 1.3 it served 75.5% of aircraft against 86.0% for FCFS.

## Limitations

- The simulator is stylized: one merge point, discrete time, fixed geometry, no wind, and parameters that are not
  calibrated to real Advanced Air Mobility operations.
- The heuristics use full state and central sequencing, so they are a reference point and not a like-for-like
  decentralized competitor.
- Broadcasts are assumed honest. An aircraft that misreports its delay to collect transfers is not modelled, and
  transfers exist only as training reward, with no settlement mechanism at deployment.
- Policies are feed-forward with no memory, and the team-reward baseline has no centralized critic. Baselines
  share one hyperparameter configuration and were not tuned individually.
- Five seeds give wide intervals, and the fixed `w=1` was chosen on three development seeds.
- Generalization covers aircraft count and demand only. Branch geometry and capacity match training.
- The full run took longer than the 20-minute target on a machine shared with other workloads. Its duration on an
  idle laptop has not been measured.
