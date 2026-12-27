# Preregistration (DRAFT until crossing.run.0 has been read): does practice in one domain help in another?

Draft of 2026-12-27 10:11 UTC. Known: parts of development seed 0. Confirmatory: seeds 1 to 6, none started.

**Learner.** A neural judge of candidate computations (what to add next, when to stop) that starts from the same random weights in every arm of a seed. **Target:** columns of held-out real tables to be predicted from 32, 64 or 128 rows; 192 problems per size and seed, rows of other blocks for the score. **Domains of practice:** real tables of the training split, functions composed of the learner's own operations ("mathematics"), 24 laws of physics.

| Arm of the directive | Here | Updates |
|---|---|---|
| A target only | `none 1500` | 1500 on tables |
| B, D other domains first | `physics N`, `invented N`, `others N` (both) | 1500 elsewhere, then N = 0, 150 or 1500 on tables |
| C mixed | `mixed` | 1500, half tables, half others |
| E shuffled | `shuffled 0` | 1500 on tables whose answers are exchanged between rows |
| F longer target only | `tables N` | 1500 on other tables, then N |
| G untrained | `none 0` | none |
| transplants | `rank X, stop Y` | choosing from one practice, stopping from the other |

Rules without practice: best of five thresholds chosen on training tables (`conventional`), permutation test (`scrambled`), choice by the independent rows (`privileged`, ceiling).

**Unit.** Training seed with own practice worlds and own examination problems (6). The held-out tables are the same 16 for all seeds: intervals hold for new trainings and problems, not for new tables. Mean log independent loss over the three sizes, 95% t interval, margin 0.02. Code: `evidence.claim_transfer`.

| Claim | Difference | Decision | Expectation |
|---|---|---|---|
| practice in other domains helps before short practice on tables | none 150 minus others 150 | above 0, mean at least 0.02 | open |
| it is worth as much as equally long practice on tables | others 1500 minus tables 1500 | whole interval below 0.02 | open |
| mixed practice is worth as much as practice on tables alone | mixed minus none 1500 | whole interval below 0.02 | open |
| the lessons must be true | shuffled 0 minus others 0 | above 0, mean at least 0.02 | open |
| the trained judge beats the best rule without practice | better of conventional and scrambled minus tables 1500 | above 0, mean at least 0.02 | open |

Reported without a test: every single domain, all sizes, transplants, number of computations added, distance to the privileged choice.
