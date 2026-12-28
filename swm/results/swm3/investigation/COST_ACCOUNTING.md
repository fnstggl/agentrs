# Cost accounting

Written by `experiments/swm3/handoff/registry.py` from `runs/`. Do not edit by hand.

All work ran on 4 CPU cores with one thread per job. Money spent: $0. Failed and rejected runs are included; times of failed runs are lower bounds. Hours in the table are hours *of a process*: with more processes than cores they exceed its processor time.

**All processor time of this machine,** scripts run by hand, tests and independent checks included: 86.2 hours in 22.6 hours since its start (4 cores).

| family | finished | failed | hours |
|---|---|---|---|
| twins | 70 | 2 | 17.36 |
| procedures | 66 | 0 | 15.65 |
| climbing | 18 | 0 | 10.10 |
| buy | 43 | 0 | 8.19 |
| forming | 10 | 1 | 11.32 |
| crossing | 11 | 0 | 6.59 |
| inventor | 27 | 0 | 6.13 |
| priors | 117 | 0 | 6.31 |
| main | 7 | 0 | 5.40 |
| remembering | 14 | 0 | 5.23 |
| depth | 20 | 0 | 4.81 |
| doubting | 10 | 1 | 4.11 |
| growing | 6 | 0 | 3.82 |
| tryouts | 31 | 0 | 3.42 |
| choosing | 1 | 0 | 1.45 |
| trees | 11 | 0 | 1.11 |
| building | 4 | 0 | 0.90 |
| scouting | 10 | 1 | 0.96 |
| school | 1 | 0 | 0.64 |
| crowd | 5 | 0 | 0.58 |
| lr | 4 | 0 | 0.55 |
| tune | 6 | 0 | 0.54 |
| researcher | 22 | 0 | 0.48 |
| heirs | 16 | 0 | 0.35 |
| recursion | 5 | 0 | 0.32 |
| cmp | 17 | 0 | 0.21 |
| sequences | 3 | 0 | 0.20 |
| spec | 10 | 0 | 0.17 |
| researcher2 | 5 | 0 | 0.13 |
| think | 2 | 0 | 0.06 |
| selfset | 2 | 0 | 0.05 |
| **sum** | 574 | 5 | **117.17** |

Starts that never reported an end: 16, together at most 4.40 hours (until the same worker started again); not in the table: building.wrong.0 (9 min), twins.full6.0 (2 min), forming.pool.1002 (98 min), twins.full7.13 (6 min), growing.plaids.1001 (10 min), main.blindflat.1 (4 min), heirs.youth.1103 (4 min), building.all.0 (0 min), school.A.16.0.5.100 (0 min), school.A.64.0.5.100 (0 min), school.A.16.0.5.100 (2 min), school.A.64.0.5.100 (0 min), climbing.1 (9 min), scouting.alone.0 (4 min), depth.flat.0.001.2 (2 min), remembering.1001 (113 min).

Jobs that ran more than once, earlier runs included in the table: procedures.0 (1666 s more), spec.main.gated.0 (40 s more), spec.main.blind.0 (45 s more), forming.pool.0 (7572 s more), forming.poolflat.0 (794 s more), priors.waves.0 (316 s more), priors.rings.0 (332 s more), priors.plaids.0 (341 s more), priors.stripes.0 (390 s more), priors.smooth.0 (377 s more), priors.thin.waves.0 (189 s more), priors.thin.stripes.0 (296 s more), priors.thin.rings.0 (132 s more), priors.thin.plaids.0 (80 s more), researcher.headroom (109 s more).

Not counted: tests, scratch checks, the time of the assistant that wrote the code, work of the A40 worker (its own records are under `results/swm3/fleet`).

## Meta-cost and break-even

`C_average(N) = C_meta / N + C_adaptation`. Filled per mechanism from its own record; a mechanism without a confirmed advantage has no break-even.

| mechanism | record | what is stored about cost |
|---|---|---|
| memory of computations | remembering_0 | {"cpu_s": 26.2, "tasks": 48, "offered": 70, "merged": 36, "candidates": 693996} |
