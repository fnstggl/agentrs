# Cost accounting

Written by `experiments/swm3/handoff/registry.py` from `runs/`. Do not edit by hand.

All work ran on 4 CPU cores with one thread per job. Money spent: $0. Failed and rejected runs are included; times of failed runs are lower bounds.

| family | finished | failed | CPU hours |
|---|---|---|---|
| climbing | 10 | 0 | 6.84 |
| crossing | 9 | 0 | 6.22 |
| inventor | 27 | 0 | 6.13 |
| remembering | 14 | 0 | 5.23 |
| procedures | 10 | 0 | 5.65 |
| twins | 32 | 2 | 5.12 |
| main | 4 | 0 | 2.34 |
| buy | 5 | 0 | 1.89 |
| choosing | 1 | 0 | 1.45 |
| trees | 11 | 0 | 1.11 |
| forming | 2 | 1 | 2.84 |
| building | 4 | 0 | 0.90 |
| scouting | 10 | 1 | 0.96 |
| school | 1 | 0 | 0.64 |
| lr | 4 | 0 | 0.55 |
| researcher | 22 | 0 | 0.48 |
| doubting | 2 | 1 | 0.44 |
| recursion | 5 | 0 | 0.32 |
| tune | 4 | 0 | 0.32 |
| sequences | 3 | 0 | 0.20 |
| researcher2 | 5 | 0 | 0.13 |
| selfset | 2 | 0 | 0.05 |
| spec | 2 | 0 | 0.02 |
| think | 1 | 0 | 0.01 |
| **sum** | 190 | 5 | **49.85** |

Starts that never reported an end: 14, together at most 2.73 hours (until the same worker started again); not in the table: building.wrong.0 (9 min), twins.full6.0 (2 min), building.all.0 (0 min), school.A.16.0.5.100 (0 min), school.A.64.0.5.100 (0 min), school.A.16.0.5.100 (2 min), school.A.64.0.5.100 (0 min), climbing.1 (9 min), scouting.alone.0 (4 min), main.untied.0 (9 min), remembering.1001 (113 min), twins.shuffled7.4 (4 min), doubting.1001 (1 min), buy.confirm.full.1 (12 min).

Jobs that ran more than once, earlier runs included in the table: procedures.0 (1666 s more), researcher.headroom (109 s more).

Not counted: tests, scratch checks, the time of the assistant that wrote the code, work of the A40 worker (its own records are under `results/swm3/fleet`).

## Meta-cost and break-even

`C_average(N) = C_meta / N + C_adaptation`. Filled per mechanism from its own record; a mechanism without a confirmed advantage has no break-even.

| mechanism | record | what is stored about cost |
|---|---|---|
| memory of computations | remembering_0 | {"cpu_s": 26.2, "tasks": 48, "offered": 70, "merged": 36, "candidates": 693996} |
