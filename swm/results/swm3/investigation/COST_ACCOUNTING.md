# Cost accounting

Written by `experiments/swm3/handoff/registry.py` from `runs/`. Do not edit by hand.

All work ran on 4 CPU cores with one thread per job. Money spent: $0. Failed and rejected runs are included; times of failed runs are lower bounds. Hours in the table are hours *of a process*: with more processes than cores they exceed its processor time.

**All processor time of this machine,** scripts run by hand, tests and independent checks included: 82.0 hours in 21.6 hours since its start (4 cores).

| family | finished | failed | hours |
|---|---|---|---|
| twins | 64 | 2 | 15.48 |
| procedures | 38 | 0 | 14.84 |
| climbing | 18 | 0 | 10.10 |
| buy | 43 | 0 | 8.19 |
| forming | 10 | 1 | 11.32 |
| crossing | 11 | 0 | 6.59 |
| inventor | 27 | 0 | 6.13 |
| remembering | 14 | 0 | 5.23 |
| main | 6 | 0 | 4.92 |
| depth | 19 | 0 | 4.77 |
| priors | 98 | 0 | 5.45 |
| doubting | 10 | 1 | 4.11 |
| tryouts | 27 | 0 | 3.16 |
| growing | 4 | 0 | 2.52 |
| choosing | 1 | 0 | 1.45 |
| trees | 11 | 0 | 1.11 |
| building | 4 | 0 | 0.90 |
| scouting | 10 | 1 | 0.96 |
| school | 1 | 0 | 0.64 |
| crowd | 5 | 0 | 0.58 |
| lr | 4 | 0 | 0.55 |
| tune | 6 | 0 | 0.54 |
| researcher | 22 | 0 | 0.48 |
| recursion | 5 | 0 | 0.32 |
| sequences | 3 | 0 | 0.20 |
| cmp | 16 | 0 | 0.19 |
| spec | 6 | 0 | 0.16 |
| researcher2 | 5 | 0 | 0.13 |
| think | 2 | 0 | 0.06 |
| selfset | 2 | 0 | 0.05 |
| **sum** | 492 | 5 | **111.16** |

Starts that never reported an end: 17, together at most 3.90 hours (until the same worker started again); not in the table: building.wrong.0 (9 min), twins.full6.0 (2 min), priors.thin.stripes.1010 (2 min), twins.bound7.3.long (16 min), forming.pool.1002 (33 min), tryouts.youth.1011 (6 min), twins.summed7.12 (11 min), growing.waves.1001 (27 min), building.all.0 (0 min), school.A.16.0.5.100 (0 min), school.A.64.0.5.100 (0 min), school.A.16.0.5.100 (2 min), school.A.64.0.5.100 (0 min), climbing.1 (9 min), scouting.alone.0 (4 min), cmp.crowd.tables.32 (0 min), remembering.1001 (113 min).

Jobs that ran more than once, earlier runs included in the table: procedures.0 (1666 s more), spec.main.gated.0 (40 s more), spec.main.blind.0 (45 s more), forming.pool.0 (7572 s more), forming.poolflat.0 (794 s more), priors.waves.0 (316 s more), priors.rings.0 (332 s more), priors.plaids.0 (341 s more), priors.stripes.0 (390 s more), priors.smooth.0 (377 s more), priors.thin.waves.0 (189 s more), priors.thin.stripes.0 (296 s more), priors.thin.rings.0 (132 s more), priors.thin.plaids.0 (80 s more), researcher.headroom (109 s more).

Not counted: tests, scratch checks, the time of the assistant that wrote the code, work of the A40 worker (its own records are under `results/swm3/fleet`).

## Meta-cost and break-even

`C_average(N) = C_meta / N + C_adaptation`. Filled per mechanism from its own record; a mechanism without a confirmed advantage has no break-even.

| mechanism | record | what is stored about cost |
|---|---|---|
| memory of computations | remembering_0 | {"cpu_s": 26.2, "tasks": 48, "offered": 70, "merged": 36, "candidates": 693996} |
