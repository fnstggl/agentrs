# ws track — pre-registered full run (DEV results)

The learner is `swm2.ws.WakeSleepLearner`, run exactly as fixed in `PREREG.md`:
- CPU only, $0, no model calls;
- portfolio wake;
- experience wake at 20,000 evaluations, sleep every 16 tasks;
- checkpoints at E ∈ {0, 8, 16, 32, 64, 128, 256, 512, 1071}.

These are DEV results. VAL_B and VAL_C were not run.

Concept labels (generator metadata) were used only in the analysis (`ws_analyze.py`). This file and `ws_results.json`
hold counts only: no grids and no programs.

Abbreviations:
- **"coverage"**: at least one demo-consistent program found.
- **"correct"**: the selected program is right on all 10 test queries.
- **"evals"**: program evaluations, the search-cost unit.

Raw per-task logs, checkpoints and per-task diagnosis stay under `/home/user/carc/ws/` (container only).

## 1. Summary

| | result |
|---|---|
| **WS1** familiar concepts: cheaper acquisition | **supported** — but on 3 and 8 paired tasks with very wide CIs (below) |
| **WS2** no negative transfer to unfamiliar concepts | **supported** — EVAL_C correct 5 → 7 at 5k; 10 → 9 at 20k (within the −1 tolerance) |
| **WS3** compounding: E1071 benefit > E128 benefit | **supported** on point estimates; CIs overlap completely |
| **WS4** learning a new concept faster (Level D) | **NOT supported** — diff-in-diff −0.019, CI [−0.16, 0.10]; no learning within a new concept at either E |
| **WS5** retention ≥ 98% within the budget each task needed | **NOT supported** — 88.7% at E1071 (91.0% at E512). Verified solutions are retained: 209/210 at the needed budget, 210/210 at 20k. Almost all losses are solutions the learner itself had rejected as spurious. |

**What experience did:**
- **Cheaper on familiar concepts.** At B = 5k, EVAL_B coverage 3 → 10/72 and correct 2 → 8, so E1071 at 5k matches
  E0 at 20k (10/72 coverage, 7 correct) for a quarter of the search. At B = 20k the gain is small: 10 → 12 coverage,
  7 → 9 correct.
- **New experience tasks** (exploratory): on the last 175 experience tasks the learner-in-stream solved 52 against 39
  for the base DSL at the same 20k budget, and 39 against 27 correct, with no task lost. On the paired solved set the
  median evals to first solution fell from 2,022 to 79.
- **Unfamiliar concepts:** no gain at 20k (12 → 12 coverage). At 5k there is a gain (7 → 10, correct 5 → 7) from
  cheaper search, not new capability.
- **Ceiling.** About 90% of EVAL failures at E1071 are DSL reach: the base DSL finds no consistent program within 100k
  evaluations either.

**Strongest evidence against our interpretation:**
- **No library beats the full learner.** The stream without the library solved more experience tasks (302 vs 266) and
  its E1071 checkpoint does better on both EVAL_B (13/10 vs 10/8) and EVAL_C (13/10 vs 10/7).
- **Order variance is large.** The shuffled-order run of the full learner reached 8/6 and 10/6.
- **The speed-up rests on very few tasks.** Paired sets are 3 (5k) and 8 (20k) tasks. Learning curves are
  non-monotone.
- **C-dream stays at E0 level.** The C-dream control (generic dreams only) stays near E0 (5/3 and 7/5). So the gains
  come from real experience, but the library's share of them is negative in this run.

## 2. Learning curves (frozen copy per evaluation task)

Columns:
- **"paired"**: tasks solved (or correct) at both E0 and E.
- **"speed-up"**: median evals E0 ÷ median evals E on that paired set.
- **Portfolio accounting:** a program found in phase 2 is charged B/2 plus its phase-2 evaluations.


**EVAL_B, B = 5000** (n = 72)

| E | coverage | correct (all 10) | per-query acc | oracle | paired solved w/ E0 | median evals 1st consistent E0 → E (paired) | speed-up | paired correct w/ E0 | median evals 1st correct E0 → E | selected uses abstraction (correct) | CPU s/task |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 3 | 2 | 4.0% | 2 | 3 | 2481 → 2481 | 1.00× | 2 | 2574 → 2574 | 0 (0) | 1.00 |
| 8 | 5 | 2 | 4.7% | 3 | 3 | 2481 → 1094 | 2.27× | 1 | 2666 → 1568 | 0 (0) | 0.89 |
| 16 | 5 | 4 | 6.0% | 4 | 3 | 2481 → 345 | 7.19× | 2 | 2574 → 1004 | 3 (3) | 1.09 |
| 32 | 5 | 3 | 5.3% | 4 | 3 | 2481 → 237 | 10.47× | 2 | 2574 → 402 | 3 (2) | 1.33 |
| 64 | 5 | 4 | 6.8% | 4 | 3 | 2481 → 181 | 13.71× | 2 | 2574 → 275 | 4 (4) | 1.19 |
| 128 | 6 | 5 | 7.4% | 5 | 3 | 2481 → 120 | 20.68× | 2 | 2574 → 1070 | 5 (4) | 1.08 |
| 256 | 8 | 4 | 9.0% | 4 | 3 | 2481 → 370 | 6.71× | 2 | 2574 → 360 | 7 (4) | 0.97 |
| 512 | 6 | 4 | 7.6% | 4 | 3 | 2481 → 286 | 8.67× | 2 | 2574 → 144 | 6 (4) | 0.87 |
| 1071 | 10 | 8 | 13.2% | 8 | 3 | 2481 → 21 | 118.14× | 2 | 2574 → 14 | 10 (8) | 0.83 |

**EVAL_B, B = 20000** (n = 72)

| E | coverage | correct (all 10) | per-query acc | oracle | paired solved w/ E0 | median evals 1st consistent E0 → E (paired) | speed-up | paired correct w/ E0 | median evals 1st correct E0 → E | selected uses abstraction (correct) | CPU s/task |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 10 | 7 | 12.9% | 7 | 10 | 6012 → 6012 | 1.00× | 7 | 6078 → 6078 | 0 (0) | 3.29 |
| 8 | 8 | 3 | 7.1% | 4 | 7 | 5108 → 1942 | 2.63× | 3 | 5108 → 1942 | 0 (0) | 3.67 |
| 16 | 8 | 5 | 9.3% | 5 | 7 | 5108 → 1313 | 3.89× | 4 | 3887 → 782 | 3 (3) | 4.37 |
| 32 | 10 | 6 | 11.4% | 7 | 9 | 5947 → 4474 | 1.33× | 5 | 5108 → 567 | 3 (2) | 4.55 |
| 64 | 13 | 8 | 14.7% | 8 | 9 | 6078 → 945 | 6.43× | 7 | 6078 → 945 | 7 (4) | 4.53 |
| 128 | 12 | 7 | 14.6% | 7 | 7 | 5108 → 2020 | 2.53× | 5 | 5108 → 2020 | 10 (5) | 4.33 |
| 256 | 9 | 5 | 10.4% | 5 | 6 | 3887 → 396 | 9.82× | 4 | 3887 → 571 | 8 (5) | 3.82 |
| 512 | 10 | 7 | 12.6% | 7 | 7 | 5108 → 726 | 7.04× | 5 | 5108 → 726 | 8 (5) | 3.82 |
| 1071 | 12 | 9 | 15.4% | 9 | 8 | 5593 → 764 | 7.33× | 6 | 5593 → 629 | 12 (9) | 3.10 |

**EVAL_C, B = 5000** (n = 40)

| E | coverage | correct (all 10) | per-query acc | oracle | paired solved w/ E0 | median evals 1st consistent E0 → E (paired) | speed-up | paired correct w/ E0 | median evals 1st correct E0 → E | selected uses abstraction (correct) | CPU s/task |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 7 | 5 | 15.5% | 6 | 7 | 926 → 926 | 1.00× | 5 | 1197 → 1197 | 0 (0) | 1.02 |
| 8 | 6 | 4 | 12.3% | 5 | 6 | 593 → 820 | 0.72× | 4 | 1062 → 820 | 0 (0) | 1.00 |
| 16 | 6 | 4 | 13.0% | 5 | 6 | 593 → 3108 | 0.19× | 4 | 1062 → 3546 | 0 (0) | 1.15 |
| 32 | 6 | 4 | 13.0% | 5 | 6 | 593 → 522 | 1.13× | 4 | 1062 → 522 | 0 (0) | 0.93 |
| 64 | 9 | 6 | 18.5% | 7 | 6 | 593 → 170 | 3.50× | 4 | 1062 → 48 | 2 (1) | 1.37 |
| 128 | 10 | 7 | 21.2% | 8 | 7 | 926 → 495 | 1.87× | 5 | 1197 → 309 | 2 (1) | 0.90 |
| 256 | 6 | 3 | 11.2% | 4 | 4 | 256 → 1246 | 0.20× | 2 | 498 → 1010 | 2 (1) | 0.96 |
| 512 | 8 | 5 | 16.2% | 6 | 6 | 593 → 155 | 3.83× | 4 | 1062 → 1039 | 6 (3) | 0.91 |
| 1071 | 10 | 7 | 22.0% | 8 | 7 | 926 → 274 | 3.38× | 5 | 1197 → 986 | 5 (2) | 0.76 |

**EVAL_C, B = 20000** (n = 40)

| E | coverage | correct (all 10) | per-query acc | oracle | paired solved w/ E0 | median evals 1st consistent E0 → E (paired) | speed-up | paired correct w/ E0 | median evals 1st correct E0 → E | selected uses abstraction (correct) | CPU s/task |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 12 | 10 | 28.0% | 11 | 12 | 1326 → 1326 | 1.00× | 10 | 5437 → 5437 | 0 (0) | 3.21 |
| 8 | 10 | 8 | 22.2% | 9 | 10 | 1205 → 1712 | 0.70× | 8 | 1326 → 3173 | 0 (0) | 3.91 |
| 16 | 10 | 8 | 23.0% | 9 | 10 | 1205 → 3642 | 0.33× | 8 | 1326 → 4919 | 0 (0) | 4.85 |
| 32 | 11 | 8 | 23.8% | 10 | 10 | 1205 → 2274 | 0.53× | 7 | 1438 → 13149 | 0 (0) | 4.72 |
| 64 | 11 | 8 | 23.5% | 9 | 9 | 1197 → 272 | 4.40× | 7 | 1213 → 271 | 2 (1) | 4.48 |
| 128 | 10 | 7 | 21.2% | 8 | 9 | 1197 → 588 | 2.04× | 7 | 1213 → 495 | 2 (1) | 3.48 |
| 256 | 10 | 7 | 21.2% | 8 | 9 | 1197 → 3583 | 0.33× | 7 | 1213 → 3583 | 2 (1) | 3.49 |
| 512 | 11 | 7 | 23.0% | 8 | 10 | 1205 → 2597 | 0.46× | 7 | 1213 → 3415 | 7 (3) | 3.73 |
| 1071 | 12 | 9 | 27.0% | 10 | 10 | 1205 → 714 | 1.69× | 8 | 1326 → 2216 | 7 (4) | 2.92 |

### Verdicts

How to read the curves:
- **Familiar concepts.** On EVAL_B, coverage and accuracy at 5k rise overall, with dips: coverage 3 → 5–6 → 8 →
  6 → 10. CPU per task falls from 1.00 to 0.83 s at 5k and from 3.3 to 3.1 s at 20k.
- **Unfamiliar concepts.** On EVAL_C the 20k curve dips at E8–E512 (correct 10 → 7–8) and recovers at E1071 (9). The
  portfolio limits but does not remove the cost of learned preferences on unfamiliar tasks.
- **Abstraction use on new tasks.** At E1071, 10 of the 10 solved EVAL_B tasks at 5k select a program that calls a
  learned abstraction (8 correct). On EVAL_C at 20k it is 7 of 12 (4 correct).

## 3. Pre-registered verdicts

How the statistics were computed:
- **Bootstrap.** CIs are 95% percentile intervals from a two-stage concept-clustered bootstrap (2,000 replicates).
- **WS1 and WS2** must hold at both budgets.
- **WS3** compares each checkpoint on its own paired set; the triple-paired set is a check.
- **WS4** uses AUC = trapezoid over K ∈ {0, 4, 8, 16} ÷ 16.
- **WS5** uses the exact needed budget. Enumeration is deterministic and prefix-consistent, so the smallest budget
  that finds a consistent program is 2 × min(phase-local first) for the portfolio, or the first-solution count for a
  single phase. A unit test checks that this budget solves the task and 2 evaluations fewer does not.

| hypothesis | verdict | numbers |
|---|---|---|
| WS1 | supported | **B = 5k:** speed-up 118× (2,481 → 21 median evals) on **3** paired tasks, CI [0.5, 381]; coverage 3 → 10, diff CI [0, 17]. **B = 20k:** 7.3× (5,593 → 764) on **8** paired, CI [0.5, 381]; coverage 10 → 12, diff CI [−4, 9]. |
| WS2 | supported | **B = 5k:** correct 5 → 7 (0 lost, 2 gained), diff CI [0, 8]. **B = 20k:** 10 → 9 (2 lost, 1 gained), diff CI [−6, 4]. Coverage 7 → 10 and 12 → 12. |
| WS3 | supported (point estimates only) | **B = 5k:** E128 20.7× vs E1071 118× (n = 3 each); diff CI [−11, 380]. **B = 20k:** E128 2.5× (n = 7) vs E1071 7.3× (n = 8); triple-paired (n = 7) 2.5× vs 8.3×; diff CI [−14, 380]. Coverage at 5k: E0 3, E128 6, E1071 10. |
| WS4 | NOT supported | Pooled correct over the 40 EVAL_C tasks by K = 0/4/8/16: E0 5/5/5/5, E1071 7/7/5/7. AUC 0.125 vs 0.156; diff-in-diff −0.019, CI [−0.162, 0.103]. |
| WS5 | NOT supported | E512: 121/133 (91.0%, CI [0.80, 0.98]) within the needed budget, 129/133 at 20k. E1071: 236/266 (88.7%, CI [0.79, 0.95]), 258/266 at 20k. Stream-solved tasks that entered the corpus (alternative-support-verified): **108/108 and 209/210 within the needed budget, 108/108 and 210/210 at 20k.** |

Caveats on these verdicts:
- **WS1 and WS3 rest on tiny paired sets.** With 3 tasks at 5k and 8 at 20k, the CIs cover both "no effect" and
  "huge effect". The coverage gain at 5k (3 → 10, CI [0, 17]) is the more robust half of WS1.
- **WS2** holds within its pre-registered tolerance at 20k: 1 net task lost.
- **WS5 fails because of spurious solutions.**
  - 56 stream-"solved" tasks had only programs that failed the alternative support sets, so the learner kept them out
    of its corpus.
  - 29 of the 30 losses at E1071 are among these. The learner does not preserve the search path to solutions it
    judged wrong.
  - Under the pre-registered definition (all stream-solved tasks), retention is 88.7%. For verified solutions it is
    99.5–100%.

## 4. New experience tasks: learner vs the base DSL (EXPLORATORY, not pre-registered)

The comparison is on the last 175 EXPERIENCE tasks (stream positions 897–1071). It sets the in-stream learner (state
at the time) against the base DSL (innate prior, no learning) at the same 20k budget, paired by task.

| | base DSL | learner in stream |
|---|---|---|
| consistent program found | 39 | **52** (13 gained, 0 lost) |
| verified on alternative supports / entered corpus | 28 | **41** |
| selected program correct on all test queries (analysis only) | 27 | **39** (diff CI [2, 24]) |
| median evals to first consistent, paired (39 tasks) | 2,022 | **79** |
| mean CPU s/task | 3.0 | 3.3 |

On new tasks of familiar concepts the learner both solves more and solves faster than its own starting point. This is
the clearest learning-to-acquire effect in the run, but it was not pre-registered.

## 5. Ablations (B = 5k)

| condition | E | EVAL_B coverage | EVAL_B correct | EVAL_C coverage | EVAL_C correct | stream solved / corpus (of 1,071) |
|---|---|---|---|---|---|---|
| full (portfolio) | 128 | 6 | 5 | 10 | 7 | 266 / 210 |
| full (portfolio) | 1071 | 10 | 8 | 10 | 7 | |
| no library | 128 | 8 | 4 | 11 | 7 | **302 / 252** |
| no library | 1071 | **13** | **10** | **13** | **10** | |
| prior only (no recognition) | 128 | 5 | 3 | 9 | 6 | (main stream) |
| prior only (no recognition) | 1071 | 9 | 7 | 8 | 5 | |
| no dreams | 128 | 7 | 5 | 6 | 4 | 281 / 233 |
| no dreams | 1071 | 10 | 9 | 10 | 7 | |
| C-dream (base-DSL dreams only, no real experience) | 128 | 4 | 3 | 7 | 5 | (no wake needed) |
| C-dream (base-DSL dreams only, no real experience) | 1071 | 5 | 3 | 7 | 5 | |
| shuffled experience order | 128 | 9 | 5 | 8 | 5 | 280 / 228 |
| shuffled experience order | 1071 | 8 | 6 | 10 | 6 | |
| random ranking | 128 | 6 | 5 | 10 | 8 | (main stream) |
| random ranking | 1071 | 10 | 8 | 10 | 6 | |
| E0 reference | 0 | 3 | 2 | 7 | 5 | |

How to read the ablations:
- **Real experience matters.** C-dream, a recognizer trained on generic base-DSL dreams with no solutions, stays at the
  E0 level (5/3 and 7/5 vs 3/2 and 7/5). The gains of the learned conditions come from real experience: the corpus
  and the learned prior.
- **Recognition plus portfolio beats prior alone on unfamiliar tasks at E1071.** Full scores 10/7 on EVAL_C; prior
  only scores 8/5. This reverses the smoke run, where recognition without the portfolio lost to prior only.
- **The library is net harmful here.** Without abstractions the learned unconditional prior and recognition give the
  best E1071 results on both splits, and the most solved experience tasks.
  - With abstractions, the corpus is rewritten into a few frequent combinators. The search then concentrates on them
    and explores the base DSL less.
  - This is one run per condition. Order variance (full vs shuffled: 266 vs 280 solved; 10/8 vs 8/6 on EVAL_B) is of
    the same order as some of these differences, but the no-library margin on the stream (+36 to +22 solved) is
    larger.
- **Dreams** make no measurable difference at E1071 (10/9 vs 10/8; 10/7 vs 10/7).
- **Ranking** matters little: there are few candidates per task. Random ranking loses 1 EVAL_C task.

## 6. Level D: learning a new concept from K tasks (B = 5k, 10 EVAL_C tasks per concept)

Each cell is the number correct out of 10 at K = 0 / 4 / 8 / 16. In brackets: TARGET_STREAM tasks solved while
learning, for the K blocks 4 / 8 / 16.

| concept | E0 | E1071 |
|---|---|---|
| FilledNotFilled | 0 / 0 / 1 / 0 (0, 1, 1) | 0 / 0 / 0 / 1 (0, 1, 2) |
| HorizontalVertical | 1 / 1 / 0 / 0 (1, 2, 4) | 1 / 2 / 2 / 1 (1, 2, 4) |
| SameDifferent | 3 / 3 / 3 / 4 (3, 0, 2) | 5 / 4 / 2 / 4 (3, 0, 2) |
| TopBottom3D | 1 / 1 / 1 / 1 (0, 0, 2) | 1 / 1 / 1 / 1 (0, 0, 1) |
| **pooled (of 40)** | **5 / 5 / 5 / 5** | **7 / 7 / 5 / 7** |

- **No within-concept learning.** Neither checkpoint improves with K, and 16 tasks of a new concept are too few.
- **Too little to learn from.** Only 2–8 of the 16 stream tasks per concept were solved at all. Most new-concept tasks
  are outside the DSL's reach, so there is little to learn from.
- **The E1071 advantage is zero-shot.** It is the K = 0 difference (7 vs 5), and it does not grow.

## 7. Retention

| checkpoint | stream-solved so far | re-solved within needed budget | re-solved at 20k | corpus subset (verified): needed / 20k | alt-verified at 20k | selected correct at 20k (analysis) |
|---|---|---|---|---|---|---|
| E512 | 133 | 121 (91.0%) | 129 (97.0%) | 108/108 / 108/108 | 113 | 115 |
| E1071 | 266 | 236 (88.7%) | 258 (97.0%) | 209/210 / 210/210 | 224 | 227 |

Losses at the needed budget by concept, at E1071:

| concept | losses |
|---|---|
| InsideOutside | 8 |
| ExtractObjects | 6 |
| TopBottom2D | 4 |
| ExtendToBoundary | 3 |
| CleanUp | 3 |
| MoveToBoundary | 2 |
| Center | 2 |
| AboveBelow | 1 |
| CompleteShape | 1 |

## 8. Abstractions (E1071 library)

- **Count and nesting:** 30 abstractions, nesting depth up to 4 (14 at depth 1, 12 at 2, 3 at 3, 1 at 4).
- **Return types:** 28 Grid-valued and 2 Action-valued (e.g. "move by 1 in direction d").
- **Arity:** 0–4 parameters.
- **Corpus usage:**
  - 190 of the 210 corpus programs use at least one abstraction.
  - 27 of the 30 abstractions are used by 3 or more tasks, including nested use.
  - None is unused.
- **Most reused:**
  - the root "apply-action-to-selected-objects" combinator f0, used by 52 tasks, mostly through specialisations;
  - "select by predicate, then move or recolour" specialisations, used by 28–40 tasks.
- **Behavioural dedupe:** 37 probe witnesses separated candidate abstractions from existing ones; no probe alias was
  recorded (no candidate was behaviourally identical on every probe). No rollback was needed.
- **Library growth by E:**

| E | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1071 |
|---|---|---|---|---|---|---|---|---|
| abstractions | 0 | 1 | 1 | 5 | 8 | 11 | 18 | 30 |

- **Use on EVAL tasks:** see the curve tables. At E1071, 10/10 of the solved EVAL_B tasks at 5k use one (8 correct);
  on EVAL_C at 20k, 7/12 do (4 correct).
- **Portfolio phases in the stream** (266 solved tasks):

| found by | tasks |
|---|---|
| both phases | 216 |
| unconditioned phase only | 28 |
| recognition-conditioned phase only | 20 |
| single pre-recognizer search | 2 |

## 9. Why tasks fail at E1071 (B = 20k)

The base DSL with the innate prior was rerun at 100k evaluations on every unsolved task.

| split | not correct | DSL reach (no consistent program within 100k, base DSL) | search budget (base finds one within 100k) | selection (consistent found, selected wrong) |
|---|---|---|---|---|
| EVAL_B | 63 | **57** | 3 (2 of them correct) | 3 (no correct candidate among them) |
| EVAL_C | 31 | **25** | 3 (all 3 correct) | 3 (1 had a correct candidate) |

- **DSL reach dominates.** About 90% of failures are DSL reach.
- **Concepts entirely beyond reach on EVAL_B:** Copy, Count, Order, ExtractObjects and CleanUp. The stream also solved
  0/270 experience tasks of Copy, Count and Order.
- **Selection is a minor factor:** 6 tasks.
- **Search budget at 20k:** 6 tasks.

## 10. Timing (4 cores, shared by up to 4 concurrent streams plus evaluations)

| item | cost |
|---|---|
| main stream wake | mean 3.9 CPU s/task (median 3.4, max 18.1); 1.16 CPU-h total |
| main stream sleeps (68) | 330 CPU s total: dreams 210 s (3.1 s/sleep), recognition training 118 s (1.7 s/sleep, max 2.9 s, 810 real + 600 dream examples at the end), compression 4.4 s (max 0.25 s) |
| main stream wall | 86 min (resumed once, see §11) |
| evaluation, frozen | 1.0 CPU s/task at 5k; 3.9 at 20k; 18 passes of 112 tasks = 94 min wall |
| no-library stream | 3.1 CPU s/task, 0.93 CPU-h |
| no-dreams stream | 3.7 CPU s/task, 1.11 CPU-h |
| shuffled stream | 3.7 CPU s/task, 1.09 CPU-h |
| C-dream control | sleeps only, 5 min |
| Level D | 15 min wall (E0), 7 min (E1071) |
| retention | 8.3 + 14.5 CPU-min |
| diagnosis at 100k | 8 min wall for 88 tasks |

The whole programme ran in about 2 h 00 min of wall time, with all streams concurrent.

## 11. Incidents and deviations (all disclosed)

1. **Crash in the behavioural-dedupe comparison, fixed mid-run.**
   - **Cause:** probe results were compared with `==` when exactly one side had failed (None vs grid).
   - **Effect:** the shuffled stream crashed at its E = 96 consolidation. The other library-using streams could have
     crashed the same way.
   - **Fix:** a disagreement is now a witness. This changes behaviour only where the old code crashed; no Obj-typed
     abstraction existed, which is the other case that changed. A regression test was added.
   - **Main stream:** stopped and resumed from its E256 checkpoint (`--resume 256`). The checkpoint holds the complete
     deterministic state. The resumed block 257–272 reproduced the interrupted run exactly (same solved count, corpus
     size and library size).
   - **Other streams:** the no-dreams stream was resumed from E128 in the same way. The shuffled stream was restarted
     from scratch, and again with 4 workers when it was starved of CPU.
2. **Extra sleeps.** Sleeps at E = 8 and E = 1071 in addition to every 16 tasks, so checkpoints reflect all experience
   up to E.
3. **Level D sleeps after each K block** (4, 8, 16).
4. **Fixed-point flood fill.** `fill_enclosed`'s border flood fill now uses iterative dilation instead of a Python
   BFS. A check on 3,000 random grids found identical results, so semantics are unchanged. The smoke evaluation at E0
   reproduces exactly. One profiled wake ran 1.6× faster.
5. **C-dream stream skips wakes.** This is exact, because the control's state does not depend on them.
6. **Not pre-registered:** the late-window base-vs-learner comparison (§4), labelled exploratory.

## 12. Plain reading

- **What experience changed.** Experience made familiar-concept search much cheaper and somewhat more successful:
  - the learned unconditional prior, recognition and the library steer enumeration to the right region;
  - median evals on new familiar tasks fall 25× in-stream;
  - E1071 at 5k matches E0 at 20k on EVAL_B.
- **Transfer to unfamiliar concepts is weak.** It is limited to cheaper search at a small budget, with no gain at 20k.
  It does not grow with in-concept experience (WS4 fails).
- **What limits everything** is the DSL's reach, not search or selection. About 90% of failures have no consistent
  program within 100k base evaluations. Learned abstractions only re-weight what the DSL can already express; they do
  not create new capabilities.
- **The library hurts in this setting.** The symbolic library, the component closest to "accumulating executable
  knowledge", was net harmful on both evaluation splits and on the stream. Recognition plus portfolio helped on
  unfamiliar tasks relative to prior-only. Dreams did nothing measurable.
- **Highest-value next steps:**
  - extend the DSL's reach where the corpus shows 0% (Copy, Count, Order) — a representation problem, not a learning
    problem;
  - make library learning safe: keep the base productions' mass, or evaluate abstractions by held-out search cost
    before adoption rather than by corpus compression alone;
  - run several seeds or orders per condition, because single-run differences of 2–3 eval tasks are within order
    variance;
  - only then run VAL_B and VAL_C once.

## 13. Reproduce

All commands run from `swm/experiments/swm3/hybrid/` with `/home/user/carc/venv/bin/python`.

```
python ws_run.py stream --run main --n 1071 --budget 20000 --sleep-every 16 --ckpts 0,8,16,32,64,128,256,512,1071
python ws_run.py eval --run main --ckpts 0,8,16,32,64,128,256,512,1071 --splits EVAL_B,EVAL_C --budgets 5000,20000
python ws_run.py stream --run abl_no-library --n 1071 --budget 20000 --sleep-every 16 --ckpts 0,128,1071 --no-library
#   (likewise --no-dreams; --shuffle-experience; --cdream --skip-wake)
python ws_run.py eval --run abl_no-library --ckpts 128,1071 --budgets 5000      # and the other ablation runs
python ws_run.py eval --run main --ckpts 128,1071 --budgets 5000 --prior-only   # and --random-rank
python ws_run.py leveld --run main --ckpts 0 --ks 0,4,8,16 --budget 20000 --budgets 5000   # then --ckpts 1071
python ws_run.py retention --run main --ckpts 512,1071 --budget 20000
python ws_run.py diagnose --run main --ckpts 1071 --splits EVAL_B,EVAL_C --budgets 20000 --budget 100000
python ws_run.py coverage --start 896 --n 175 --budget 20000                    # exploratory §4
python ws_analyze.py                                                            # -> ws_results.json
```

Orchestration used three small shell loops that ran these commands as checkpoints appeared. They are kept in the
container only, at `/home/user/carc/ws/ws_pipeline*.sh`. Tests: `cd swm && python -m pytest -q tests/swm2/ws`
(33 tests).
