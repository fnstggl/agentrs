# Compute, memory and money

Everything ran on 4 CPU cores with 15 GB of memory. **Dollars: 0.** No GPU, no paid service, no pretrained model. CPU time per record is in `runs/`, per learner in `tables/costs.csv`.

## Where about 77 CPU hours went

| Work | CPU hours |
|---|---|
| Declared learner, all stages, three trainings | 12.2 |
| Other learners in development (staging, updates, optimiser, curricula, pilots) | 10.6 |
| Final worlds (all learners, whole episodes, new kinds of worlds) | 10.6 |
| Self-improvement lineages and comparisons of improvers | 8.8 |
| Training lab (practice for each arm and scoring) | 6.2 |
| Adequacy grids (steps, worlds, width, learning rate) | 5.4 |
| Library of specialists and its equal-compute control | 4.3 |
| Variety of laws, start for quick adaptation | 5 |
| First stage of the three kinds of learner | 3.2 |
| New kinds of worlds, doubt, choice of experiments, ladder, practice of the improver, rest | 11 |

The first rows are effort that a user of the declared learner would pay once; the rest is research.

## Price of learning

| | Declared learner | Engineered, strengths learned | Engineered, no earlier experience |
|---|---|---|---|
| Practice worlds (10 runs each) | 2,200 | 2,200 | 0 |
| Training of one copy, CPU hours | 3.9 | below 1, not recorded separately | 0 |
| Numbers it stores | 18,195 (75 kB) | 2,423 | 0 |
| Compute per new world, whole learning curve | 0.7 s | 0.014 s | 0.016 s |
| Runs needed in a world with practised laws to reach the third column's error after ten runs | 1 | 4 | 10 |
| The same, laws never practised | 3 | 7 | 10 |
| The same, three other simulators | 5 | not reached | 10 |

**When does the practice pay off?** Counted in experiments, 2,200 practice worlds cost 22,000 runs and save about 9 runs in each later world with practised laws, so they pay off after about 2,400 such worlds. A learner that practised in only 64 worlds (640 runs, 0.17 CPU hours) saves 7 runs per world and pays off after about 90. On laws never practised the small one saves nothing. Counted in CPU time the practice never pays in these cheap simulated worlds: the engineered learner needs a fiftieth of the time per world.

## Memory

Training a learner peaks at 1 to 2.8 GB, so at most five or six ran at once. Several jobs were ended by the operating system for lack of memory. The runner reports such jobs and they were run again. No result depends on a job that was cut short.
