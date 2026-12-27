# Preregistration: does practice in one domain help in another?

Registered 2026-12-27 10:34 UTC, before any seed 1 to 6 was started. Known: development seed 0 in full (table at the end). The control `misled` was added after that run and has never been seen.

**Learner.** A neural judge of candidate computations (what to add next, when to stop) that starts from the same random weights in every arm of a seed. **Target:** columns of held-out real tables to be predicted from 32, 64 or 128 rows; 192 problems per size and seed, rows of other blocks for the score. **Domains of practice:** real tables of the training split, functions composed of the learner's own operations ("mathematics"), 24 laws of physics.

| Arm of the directive | Here | Updates |
|---|---|---|
| A target only | `none 1500` | 1500 on tables |
| B, D other domains first | `physics N`, `invented N`, `others N` (both) | 1500 elsewhere, then N = 0, 150 or 1500 on tables |
| C mixed | `mixed` | 1500, half tables, half others |
| E shuffled | `misled N` | 1500 on the states of `others` whose outcomes are exchanged among the candidates of a problem, then N = 0 or 150 on tables: same domain, amount and distribution, false lessons |
| E, second form | `shuffled 0` | 1500 on tables whose answers are exchanged between rows; reported only, because it also changes the domain |
| F longer target only | `tables N` | 1500 on other tables, then N |
| G untrained | `none 0` | none |
| transplants | `rank X, stop Y` | choosing from one practice, stopping from the other |

Rules without practice: best of five thresholds chosen on training tables (`conventional`), permutation test (`scrambled`), choice by the independent rows (`privileged`, ceiling).

**Unit.** Training seed with own practice worlds and own examination problems (6). The held-out tables are the same 16 for all seeds: intervals hold for new trainings and problems, not for new tables. Mean log independent loss over the three sizes, 95% t interval, margin 0.02. Code: `evidence.claim_transfer`.

| Claim | Difference | Decision | Expectation |
|---|---|---|---|
| practice in other domains helps before short practice on tables | none 150 minus others 150 | above 0, mean at least 0.02 | SUPPORTED |
| it is worth as much as equally long practice on tables | others 1500 minus tables 1500 | whole interval below 0.02 | SUPPORTED |
| mixed practice is worth as much as practice on tables alone | mixed minus none 1500 | whole interval below 0.02 | UNSUPPORTED |
| the lessons must be true | misled 150 minus others 150 | above 0, mean at least 0.02 | open: practice may only teach when to stop, and false lessons teach that too |
| the trained judge beats the best rule without practice | better of conventional and scrambled minus tables 1500 | above 0, mean at least 0.02 | **UNSUPPORTED** |

Reported without a test: every single domain, all sizes, transplants, number of computations added, distance to the privileged choice.

**What the expected result would mean.** The untrained judge adds computations blindly and does harm (+0.14 against doing nothing). Practice anywhere removes most of that harm, so "helps before short practice" is a low bar. It counts as knowledge about computations only together with "the lessons must be true". If the last claim fails, no arm of this experiment is a better method than a tuned threshold; transfer is then a statement about learning speed, not about a better learner.

**Development seed 0** (mean log loss over 32, 64, 128 rows against doing nothing; lower is better):

| First practice | then 0 | then 150 | then 1500 updates on tables |
|---|---|---|---|
| none | +0.139 | +0.069 | -0.105 |
| tables | -0.103 | -0.099 | -0.097 |
| mathematics | +0.027 | -0.063 | -0.103 |
| physics | -0.009 | -0.068 | -0.081 |
| both others | +0.037 | -0.053 | -0.088 |
| tables with exchanged rows | +0.025 | | |

Mixed -0.054; tuned threshold -0.088; permutation test -0.100; choice by independent rows -0.353. Judging from tables and stopping from physics, mathematics or both: -0.077, -0.084, -0.079; the other way round -0.092, -0.073, -0.075.

## Amendment 1 (2026-12-27 11:43 UTC, after an independent reader)

At this time `crossing_run_1` existed and seed 2 was running; no number of either had been read. The reader and I used development seed 0 only. The experiment is unchanged.

1. **An equality needs a yardstick that does something.** In seed 0 the network without any first practice reached -0.105 after 1500 updates on tables, no worse than with first practice on tables (-0.096). "Others are worth as much as tables" would then pass because first practice no longer matters. New rule: SUPPORTED only if `none 1500` minus `tables 1500` is itself above 0 with mean at least 0.02; otherwise INCONCLUSIVE, "no sensitivity". This makes the claim harder; I now expect INCONCLUSIVE.
2. **Reported beside it without a test:** the same comparison after 0 and 150 updates (seed 0: tables better by 0.140 and 0.046).
3. **One table carries the gain.** `datasets/quakes` holds 13% of the problems and -0.084 of the -0.096 in seed 0. All arms are now also shown without the table that contributes most, against adding nothing, with the number of tables helped. Without it, practice made the judge do *less harm* in seed 0, not good. The six seeds are independent in training and drawing of problems, not in tables; the intervals do not cover other tables.
4. The point at which practice stops is chosen on kept-out states; for `mixed`, `others` and `misled` these all come from physics. `taken_at` is reported for every seed.
5. A transplant without its baseline says little: the ranking of an untrained judge with the stopping of the tables judge will be computed from the saved networks when all seeds are done.
