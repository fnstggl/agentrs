# Cost accounting

Written by `experiments/swm3/handoff/registry.py` from `runs/`. Do not edit by hand.

All work ran on 4 CPU cores with one thread per job. Money spent: $0. Failed and rejected runs are included; times of failed runs are lower bounds.

| family | finished | failed | CPU hours |
|---|---|---|---|
| inventor | 15 | 0 | 4.12 |
| twins | 13 | 2 | 1.82 |
| main | 2 | 0 | 0.96 |
| school | 1 | 0 | 0.64 |
| remembering | 2 | 0 | 0.59 |
| lr | 4 | 0 | 0.55 |
| researcher | 22 | 0 | 0.45 |
| crossing | 1 | 0 | 0.34 |
| recursion | 5 | 0 | 0.32 |
| building | 2 | 0 | 0.31 |
| sequences | 3 | 0 | 0.20 |
| researcher2 | 5 | 0 | 0.13 |
| scouting | 3 | 1 | 0.24 |
| spec | 2 | 0 | 0.02 |
| think | 1 | 0 | 0.01 |
| **sum** | 81 | 3 | **10.72** |

Not counted: tests, scratch checks, the time of the assistant that wrote the code, work of the A40 worker (its own records are under `results/swm3/fleet`).

## Meta-cost and break-even

`C_average(N) = C_meta / N + C_adaptation`. Filled per mechanism from its own record; a mechanism without a confirmed advantage has no break-even.

| mechanism | record | what is stored about cost |
|---|---|---|
| memory of computations | remembering_0 | {"cpu_s": 26.2, "tasks": 48, "offered": 70, "merged": 36, "candidates": 693996} |
