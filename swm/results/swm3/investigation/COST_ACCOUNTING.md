# Cost accounting

Written by `experiments/swm3/handoff/registry.py` from `runs/`. Do not edit by hand.

All work ran on 4 CPU cores with one thread per job. Money spent: $0. Failed and rejected runs are included; times of failed runs are lower bounds.

| family | finished | failed | CPU hours |
|---|---|---|---|
| inventor | 27 | 0 | 6.13 |
| remembering | 14 | 0 | 5.23 |
| climbing | 7 | 0 | 4.71 |
| crossing | 6 | 0 | 3.82 |
| twins | 23 | 2 | 3.19 |
| procedures | 6 | 0 | 3.11 |
| choosing | 1 | 0 | 1.45 |
| buy | 4 | 0 | 1.07 |
| forming | 2 | 0 | 1.02 |
| main | 2 | 0 | 0.96 |
| building | 4 | 0 | 0.90 |
| trees | 7 | 0 | 0.83 |
| scouting | 10 | 1 | 0.96 |
| school | 1 | 0 | 0.64 |
| lr | 4 | 0 | 0.55 |
| researcher | 22 | 0 | 0.45 |
| doubting | 2 | 1 | 0.44 |
| recursion | 5 | 0 | 0.32 |
| tune | 4 | 0 | 0.32 |
| sequences | 3 | 0 | 0.20 |
| researcher2 | 5 | 0 | 0.13 |
| selfset | 2 | 0 | 0.05 |
| spec | 2 | 0 | 0.02 |
| think | 1 | 0 | 0.01 |
| **sum** | 164 | 4 | **36.52** |

Starts that never reported an end: 10, together at most 2.32 hours (until the same worker started again); not in the table: building.wrong.0 (9 min), twins.full6.0 (2 min), building.all.0 (0 min), school.A.16.0.5.100 (0 min), school.A.64.0.5.100 (0 min), school.A.16.0.5.100 (2 min), school.A.64.0.5.100 (0 min), climbing.1 (9 min), scouting.alone.0 (4 min), remembering.1001 (113 min).

Not counted: tests, scratch checks, the time of the assistant that wrote the code, work of the A40 worker (its own records are under `results/swm3/fleet`).

## Meta-cost and break-even

`C_average(N) = C_meta / N + C_adaptation`. Filled per mechanism from its own record; a mechanism without a confirmed advantage has no break-even.

| mechanism | record | what is stored about cost |
|---|---|---|
| memory of computations | remembering_0 | {"cpu_s": 26.2, "tasks": 48, "offered": 70, "merged": 36, "candidates": 693996} |
