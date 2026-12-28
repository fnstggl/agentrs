# Efficiency

Written by `experiments/swm3/handoff/efficiency.py` from saved records.

## One mechanism inside another, 48 rows (memory experiment)

12 worlds (1001 to 1012). Quality: mean log independent loss relative to the start, lower is better.

| | with self-made memory | exhaustive pair search without memory |
|---|---|---|
| quality | -2.66 [-2.77, -2.55] | -2.77 [-2.84, -2.70] |
| candidates per task | 1,032,060 | 13,918,457 |
| CPU seconds per task | 0.92 | 11.61 |
| experience before the first task: candidates | 702,890 | 0 |
| CPU seconds | 11.7 | 0 |

| Tasks N | average candidates per task with memory, experience included | share of the search without memory |
|---|---|---|
| 1 | 1,734,950 | 0.125 |
| 2 | 1,383,505 | 0.099 |
| 4 | 1,207,782 | 0.087 |
| 8 | 1,119,921 | 0.080 |
| 16 | 1,075,990 | 0.077 |
| 32 | 1,054,025 | 0.076 |
| 64 | 1,043,042 | 0.075 |

Break-even in candidates: after 1 to 1 tasks. In CPU seconds: after 1.67 [1.35, 1.98] tasks.

## Three different totals

1. *Per task:* the search for one new problem, with memory or without. 2. *Experience of the learner:* everything it looked at before the first new task, its own dead ends included; the break-even above counts this. 3. *Research:* development, rejected designs, controls, rivals and examinations; 492 finished jobs, 105.7 CPU hours at the time of writing (failed runs: `COST_ACCOUNTING.md`; the assistant's own time and tests are in neither). No break-even is claimed for the third.

