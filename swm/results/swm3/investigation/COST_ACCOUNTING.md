# Cost accounting

Written by `experiments/swm3/handoff/registry.py` from `runs/`. Do not edit by hand.

All work ran on 4 CPU cores with one thread per job. Money spent: $0. Failed and rejected runs are included; times of failed runs are lower bounds.

| family | finished | failed | CPU hours |
|---|---|---|---|
| procedures | 29 | 0 | 11.92 |
| twins | 53 | 2 | 10.84 |
| climbing | 18 | 0 | 10.10 |
| buy | 41 | 0 | 7.34 |
| crossing | 11 | 0 | 6.59 |
| inventor | 27 | 0 | 6.13 |
| remembering | 14 | 0 | 5.23 |
| doubting | 10 | 1 | 4.11 |
| depth | 14 | 0 | 3.72 |
| forming | 3 | 1 | 7.54 |
| main | 5 | 0 | 3.25 |
| priors | 40 | 0 | 2.56 |
| choosing | 1 | 0 | 1.45 |
| growing | 2 | 0 | 1.14 |
| trees | 11 | 0 | 1.11 |
| building | 4 | 0 | 0.90 |
| scouting | 10 | 1 | 0.96 |
| school | 1 | 0 | 0.64 |
| lr | 4 | 0 | 0.55 |
| researcher | 22 | 0 | 0.48 |
| recursion | 5 | 0 | 0.32 |
| tune | 4 | 0 | 0.32 |
| sequences | 3 | 0 | 0.20 |
| researcher2 | 5 | 0 | 0.13 |
| tryouts | 2 | 0 | 0.10 |
| selfset | 2 | 0 | 0.05 |
| spec | 2 | 0 | 0.02 |
| think | 1 | 0 | 0.01 |
| **sum** | 344 | 5 | **87.72** |

Starts that never reported an end: 16, together at most 5.11 hours (until the same worker started again); not in the table: building.wrong.0 (9 min), twins.full6.0 (2 min), priors.smooth.1004 (0 min), twins.full7.1.long (103 min), forming.pool.1001 (23 min), tryouts.exam.clusters (0 min), building.all.0 (0 min), school.A.16.0.5.100 (0 min), school.A.64.0.5.100 (0 min), school.A.16.0.5.100 (2 min), school.A.64.0.5.100 (0 min), climbing.1 (9 min), scouting.alone.0 (4 min), growing.rings.0 (31 min), remembering.1001 (113 min), procedures.outcomes.2016 (10 min).

Jobs that ran more than once, earlier runs included in the table: procedures.0 (1666 s more), forming.pool.0 (7572 s more), priors.waves.0 (316 s more), priors.rings.0 (332 s more), priors.plaids.0 (341 s more), priors.stripes.0 (390 s more), priors.smooth.0 (377 s more), priors.thin.waves.0 (189 s more), priors.thin.stripes.0 (296 s more), priors.thin.rings.0 (132 s more), priors.thin.plaids.0 (80 s more), researcher.headroom (109 s more).

Not counted: tests, scratch checks, the time of the assistant that wrote the code, work of the A40 worker (its own records are under `results/swm3/fleet`).

## Meta-cost and break-even

`C_average(N) = C_meta / N + C_adaptation`. Filled per mechanism from its own record; a mechanism without a confirmed advantage has no break-even.

| mechanism | record | what is stored about cost |
|---|---|---|
| memory of computations | remembering_0 | {"cpu_s": 26.2, "tasks": 48, "offered": 70, "merged": 36, "candidates": 693996} |
