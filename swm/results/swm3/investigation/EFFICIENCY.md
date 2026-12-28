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

## Trainings of real networks (investigations with experience)

12 youths. Regret: mean log loss of the named update rule above the best of 256, on fresh networks; mean of the unfamiliar kinds (table, digits, sequence), in brackets familiar kinds.

| investigator | trainings before the first target | after 0 | after 1 | after 2 | after 4 | after 8 | after 16 |
|---|---|---|---|---|---|---|---|
| own | 2304 | 0.303 (0.220) | 0.303 (0.220) | 0.230 (0.149) | 0.182 (0.108) | 0.162 (0.094) | 0.142 (0.080) |
| own small | 768 | 0.396 (0.418) | 0.396 (0.418) | 0.271 (0.262) | 0.217 (0.196) | 0.179 (0.148) | 0.154 (0.118) |
| random | 2304 | 0.408 (0.476) | 0.408 (0.476) | 0.331 (0.358) | 0.263 (0.257) | 0.219 (0.183) | 0.181 (0.142) |
| frozen | 2304 | 0.342 (0.319) | 0.342 (0.319) | 0.292 (0.235) | 0.228 (0.156) | 0.178 (0.120) | 0.150 (0.096) |
| elimination | 2304 | 0.283 (0.213) | 0.283 (0.213) | 0.199 (0.125) | 0.166 (0.101) | 0.166 (0.093) | 0.169 (0.090) |
| everything | 36864 | 0.279 (0.180) | 0.279 (0.180) | 0.180 (0.096) | 0.136 (0.065) | 0.133 (0.061) | 0.130 (0.057) |
| own, adapting | 2304 | 0.303 (0.220) | 0.303 (0.220) | 0.221 (0.129) | 0.179 (0.108) | 0.161 (0.099) | 0.149 (0.081) |
| exchanged | 2304 | 0.820 (1.225) | 0.820 (1.225) | 0.520 (0.689) | 0.329 (0.405) | 0.258 (0.317) | 0.191 (0.204) |
| no experience: random | 0 | 0.793 (1.185) | 0.793 (1.185) | 0.573 (0.854) | 0.377 (0.553) | 0.264 (0.354) | 0.201 (0.237) |
| no experience: usual list | 0 | 0.397 (0.816) | 0.397 (0.816) | 0.399 (0.800) | 0.398 (0.801) | 0.291 (0.529) | 0.224 (0.313) |
| no experience: Gaussian process | 0 | 1.089 (1.625) | 1.484 (1.623) | 1.081 (1.207) | 0.717 (0.759) | 0.373 (0.393) | 0.165 (0.241) |

**To be as good as 16 random tries** (regret 0.201):

| investigator | trainings per target | per target with experience spread over 10 / 100 / 1000 targets | experience paid back after |
|---|---|---|---|
| own | 4 | 234.4 / 27.0 / 6.3 | 192 targets |
| own small | 8 | 84.8 / 15.7 / 8.8 | 96 targets |
| random | 16 | 246.4 / 39.0 / 18.3 | never |
| frozen | 8 | 238.4 / 31.0 / 10.3 | 288 targets |
| elimination | 2 | 232.4 / 25.0 / 4.3 | 165 targets |
| everything | 2 | 3688.4 / 370.6 / 38.9 | 2634 targets |
| own, adapting | 4 | 234.4 / 27.0 / 6.3 | 192 targets |
| exchanged | 16 | 246.4 / 39.0 / 18.3 | never |
| no experience: random | 16 | 16.0 / 16.0 / 16.0 | nothing to pay back |
| no experience: usual list | not reached with 16 | | |
| no experience: Gaussian process | 16 | 16.0 / 16.0 / 16.0 | nothing to pay back |

Trainings on new targets are not smaller or cheaper than those of the experience; both count one each. The outcomes shown to an investigator are single trainings; only the judgement uses three more.

## Three different totals

1. *Per task:* the search for one new problem, with memory or without. 2. *Experience of the learner:* everything it looked at before the first new task, its own dead ends included; the break-even above counts this. 3. *Research:* development, rejected designs, controls, rivals and examinations; 506 finished jobs, 107.6 CPU hours at the time of writing (failed runs: `COST_ACCOUNTING.md`; the assistant's own time and tests are in neither). No break-even is claimed for the third.

