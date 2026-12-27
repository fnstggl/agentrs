# Cost accounting

Written by `experiments/swm3/handoff/registry.py` from `runs/`. Do not edit by hand.

All work ran on 4 CPU cores with one thread per job. Money spent: $0. Failed and rejected runs are included; times of failed runs are lower bounds.

| family | finished | failed | CPU hours |
|---|---|---|---|
| inventor | 12 | 0 | 1.87 |
| twins | 10 | 2 | 1.38 |
| main | 2 | 0 | 0.96 |
| school | 1 | 0 | 0.64 |
| lr | 4 | 0 | 0.55 |
| researcher | 22 | 0 | 0.45 |
| recursion | 5 | 0 | 0.32 |
| building | 2 | 0 | 0.31 |
| sequences | 3 | 0 | 0.20 |
| remembering | 1 | 0 | 0.19 |
| researcher2 | 5 | 0 | 0.13 |
| spec | 2 | 0 | 0.02 |
| think | 1 | 0 | 0.01 |
| scouting | 1 | 1 | 0.15 |
| **sum** | 71 | 3 | **7.20** |

Not counted: tests, scratch checks, the time of the assistant that wrote the code, work of the A40 worker (its own records are under `results/swm3/fleet`).

## Meta-cost and break-even

`C_average(N) = C_meta / N + C_adaptation`. Filled per mechanism from its own record; a mechanism without a confirmed advantage has no break-even.

| mechanism | record | what is stored about cost |
|---|---|---|
| memory of computations | remembering_0 | {"cpu_s": 26.2, "tasks": 48, "offered": 70, "merged": 36, "candidates": 693996} |
