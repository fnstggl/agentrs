# Learner budget exhaustion in the ServeLearnBench runs (found 09:10 UTC, post hoc)

**Summary.** In most DeepSeek runs the learner often spent its whole token budget on reasoning. It returned no
answer, so that block taught the memory nothing. This happened far more for consolidated notes than for SWM on
banking_l1, and for both on banking_l2. Every DeepSeek comparison between SWM and notes is therefore confounded by
how often each learner actually updated its memory. The GLM runs are not affected.

## How it was found
swm_v2 seed 1 finished at 09:06 and beat SWM by about 30 points on banking_l2 hidden tasks. Yet its change verifier
had rejected only 4 claims, and 0 in seed 0, which cannot explain a 30-point gain. Counting the learner log's
errors showed that SWM's banking_l2 learner failed to parse in 30 and 37 of 45 blocks, against 13 and 14 for
swm_v2. The cost ledger shows why: those calls end at exactly the `max_tokens` budget, almost all of it reasoning.

## Budgets (set by me, unequal between methods)
- SWM learner (`learn_rules`): 12,000 tokens per call (reasoning + answer). `--learn-max-tokens`, default 12000.
- Notes learner (`learn_notes`, `consolidate_notes`): 6,000 tokens per call, hard-coded.
- Both use thinking enabled and effort `high` (DeepSeek), the same as the executor's effort.

The budgets were never equalised or checked for exhaustion before the controlled runs. The notes budget was half
the SWM budget.

## Counts (`scripts/slb_learner_truncation.py` → `results/analysis/slb_learner_truncation.json`)
"Calls at cap" counts learner calls whose completion tokens reached the budget (ledger). "No-update blocks" counts
blocks whose update produced nothing: an SWM block with unparseable learner output, or a notes block that added no
text.

| run | learner | cap | calls at cap | no-update blocks |
|---|---|---|---|---|
| slb_b1_g_swm_glm_s0 / s1 | GLM | 12000 | 0/28, 0/28 | 0/28, 0/28 |
| slb_b1_g_notesc_glm_s0 | GLM | 6000 | 0/28 | 0/28 |
| slb_b1_swm_s0 / s1 | DS | 12000 | 0/28, 1/28 | 2/28, 2/28 (7%) |
| slb_b1_notesc_s0 / s1 | DS | 6000 | 33/53, 28/54 | 16/28, 15/28 (54–57%) |
| slb_b1_swm_pro_s0 | DS-Pro | 32000 | 0/35 | 1/28 |
| slb_b2_swm_s0 / s1 | DS | 12000 | 39/59, 40/63 | 30/45, 37/45 (67–82%) |
| slb_b2_notesc_s0 / s1 | DS | 6000 | 55/62, 54/65 | 37/45, 38/45 (82–84%) |
| slb_b2_swmv2_s0 / s1 | DS | 12000 | 18/58, 26/60 | 13/45, 14/45 (29–31%) |
| slb_chain_b1r1_swm_ds_s0 | DS | 12000 | 6/71 | 3/47 (6%) |
| slb_chain_b1r1_notesc_ds_s0 | DS | 6000 | 40/75 | 27/47 (57%) |
| slb_chain_b1r1_swm_glm_s0 | GLM | 12000 | 0/35 | 0/35 |
| slb_chain_b1r1_notes_consolidated_scoped_glm_s0 | GLM | 6000 | 1/37 | 1/37 |
| slb_b2_g_swm_glm_s0 / slb_b2_g_notesc_glm_s0 | GLM | 12000 / 6000 | 0/31, 5/38 | 9/27, 10/30 (these are the calls refused by the resume cap bug from W2 on; already no-claim) |

Median learner completion and reasoning tokens per call (ledger):

| run | completion | reasoning |
|---|---|---|
| DS SWM, banking_l1 | 3,168 | 2,192 |
| DS notes, banking_l1 | 6,000 (cap) | 6,000 |
| DS SWM, banking_l2 | 12,000 (cap) | 12,000 |
| DS notes, banking_l2 | 6,000 (cap) | 6,000 |
| DS swm_v2, banking_l2 | 7,649 | 5,957 |
| GLM SWM, banking_l1 | 1,138 | 391 |
| GLM notes, banking_l1 | 1,242 | 666 |

The DS notes learner reasons past 6,000 tokens even on banking_l1, where the DS SWM learner needs about 2,200. We
do not know whether the notes learner would finish with a larger budget. That is what the equal-budget pilot checks.

## What this changes
| earlier claim | status now |
|---|---|
| banking_l1, DS: SWM beats notes by +42.3 [31.0, 53.0] on hidden test tasks | **confounded.** The notes learner made no update in 54–57% of blocks, SWM in 7%. Not evidence for the architecture. |
| "The DS gap is a weak notes builder; SWM structure makes the same model a better builder" | **withdrawn.** The DS notes builder was starved by a budget that I set, not shown to be weaker. GLM-built notes transplanted to DS (95.2) are consistent with this. |
| banking_l2 pre-registered test: +3.0 [−4.8, 11.0], no difference; SWM harms FS (−13.4) | **recorded as pre-registered, but it did not test learning as intended.** Both learners made no update in 67–84% of blocks. The FS harm and the agenda leak are real properties of the memories that were built. Those memories were mostly stale, so they may not reflect what the method produces when its learner works. |
| swm_v2: +30.1 [22.3, 38.2] over SWM on banking_l2 hidden (post hoc) | **confounded.** v2's learner failed in 29–31% of blocks against 67–82%. The verifier rejected 4 claims in one seed and 0 in the other. The gain cannot be credited to the verifier. The v2 prompt (which asks for a cited failed episode) produced shorter reasoning, and that is the most likely cause. |
| Exam (F11): DS banking_l1 SWM ≈ +51 over notes; banking_l2 notes > SWM | **confounded** in both directions, for the same reason. GLM exam results are unaffected. |
| F3 cost: DS SWM learning cheaper than notes | **confounded.** Notes calls that hit the cap cost a full 6,000 tokens and return nothing. |
| DS retention chains: SWM retail W1 76.6 vs notes 50.0 | **confounded** (notes 57% no-update). Retention itself is unaffected: neither chain forgot (SWM 100 → 100, notes 89.6 → 89.6). |
| GLM banking_l1: no difference on test (+1.6 [−4.4, 7.1]); SWM ahead while serving (+11.0 [4.4, 18.6], post hoc) | **unaffected.** This is the only clean SWM-vs-notes comparison we have. |

## Fix
- `NotesMethod` takes `learn_max_tokens` (default 6000, so the earlier runs reproduce exactly).
- `run_slb.py --learn-max-tokens N` now sets the same budget for every learning method. Unset, it keeps the old
  unequal budgets. The effective budget is written to `manifest.json` (`learn_max_tokens`).
- Before any further comparison, an equal-budget pilot checks that the learners' no-update rate is near 0.

## Outcome of the fix (11:53)
- **Equal-budget pilot** (banking_l2 W0, 32,000 tokens each): 0/9 blocks without an update for both learners.
- **Pre-registered replication** (banking_l2, 2 + 2 full runs, 32,000 each): 2 of 180 blocks without an update.
  Both were SWM output that did not parse, not budget exhaustion.
- **Result:** SWM − consolidated notes on test Hidden −4.3 [−10.2, 1.6], no difference. Both methods are about
  60 points above Blind. SWM's fully-specified harm is gone (FS 99.0 / 100). See REPORT §4.2b.
