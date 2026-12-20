# Hybrid track: pre-registration (2026-12-20)

Written before any full-stream run of the wake-sleep learner (`swm2.ws`). Amendments are appended below and each is
written before the runs it governs.

## Data
- ConceptARC-100 (generated; mainlp), container only.
- Split: `experiments/swm3/hybrid/split.py`, digest d04ad419…:
  - 4 TARGET concepts (FilledNotFilled, HorizontalVertical, SameDifferent, TopBottom3D) never appear in experience;
  - EXPERIENCE: 1,071 tasks of the 12 familiar concepts, in seeded order;
  - EVAL_B: 72 familiar-concept tasks; EVAL_C: 40 target-concept tasks;
  - TARGET_STREAM: 85 tasks per target concept;
  - VAL_B (48) and VAL_C (20) reserved: run once, at the end.
- The learner sees opaque task hashes, demonstration pairs and test inputs only. Generator metadata and concept
  names are used only in analysis.
- Prior exposure: some of these tasks were attempted by earlier LLM-based systems; nothing from those runs is
  available to this learner.

## System under test (fixed for the full run)
`swm2.ws.WakeSleepLearner`:
- a typed generic grid DSL (116 productions);
- cost-ordered bottom-up enumeration with observational-equivalence pruning;
- library compression by anti-unification (MDL);
- an MLP recognition model retrained from scratch at every sleep on real solutions + 600 dreams;
- Occam selection;
- spurious solutions (failing the experience task's alternative demonstration sets) kept out of the corpus.

**Design change before the full run: portfolio wake.** The wake budget is split 50/50 between the
recognition-conditioned grammar and the unconditioned learned grammar. Reason: learned preferences must never exclude
unfamiliar solutions. Disclosure: the smoke run on EVAL_C showed recognition-only search losing 3 tasks to prior-only;
the confirmatory test of this design is VAL_C.

**Budgets.**
- Experience wake: 20,000 program evaluations per task.
- Evaluation: B ∈ {5,000, 20,000}.
- Sleep every 16 tasks.

## Checkpoints and levels
- **Checkpoints:** E ∈ {0, 8, 16, 32, 64, 128, 256, 512, 1071} experience tasks. Every evaluation task runs from its
  own frozen copy.
- **Level B:** EVAL_B (new tasks of familiar concepts).
- **Level C:** EVAL_C (unfamiliar concepts, zero-shot).
- **Level D (learning speed on a new concept):** for each target concept and each of E ∈ {0, 1071}, an independent copy
  learns online through K = 0, 4, 8, 16 tasks of that concept's TARGET_STREAM. After each K, frozen evaluation on
  that concept's 10 EVAL_C tasks.
- **Retention:** every experience task solved during the stream is re-solved from later checkpoints.

## Hypotheses
- **WS1 (experience makes acquisition cheaper, familiar).** On EVAL_B tasks solved at both E = 0 and E = 1071, the
  median evaluations to the first consistent program fall at least 2×; and EVAL_B coverage at B = 5k rises.
- **WS2 (no negative transfer, unfamiliar).** EVAL_C accuracy at E = 1071 is not lower than at E = 0 (paired,
  −1 task tolerance).
- **WS3 (compounding, not one-off).** The WS1 benefit at E = 1071 exceeds that at E = 128 (more experience, more
  benefit).
- **WS4 (learning to learn a new concept).** Level D: the area under the accuracy curve over K is larger for
  E = 1071 than for E = 0, beyond the K = 0 (zero-shot) difference.
- **WS5 (retention).** At least 98% of stream-solved experience tasks are re-solved at later checkpoints within the
  budget used to solve them.

## Controls and ablations (all on the CPU, $0)
- no library (base DSL + recognition);
- no recognition (learned prior only);
- no dreams;
- **C-dream:** recognition trained only on dreams from the BASE DSL, no real experience. It controls for "a generic
  grammar model alone does it";
- shuffled experience order;
- random candidate ranking.

## Statistics
- Paired by task.
- Bootstrap over tasks, clustered by concept.
- Ratios are reported on the paired solved sets with their counts.
- The DEV results here are exploratory. VAL_B / VAL_C are run once, after the design is frozen, for the confirmatory
  claims.

## Amendment L1 (2026-12-20, before any L1 run): why the library lost, and the fix to be tested

**Diagnosis (DEV, experience tasks only):**
- In the full run, the no-library ablation beat the full learner from the first 128 experience tasks onwards (31 vs 27
  solved) and in every 128-task window.
- 41 of the 47 tasks only the no-library stream solved were found by its recognition-conditioned phase.
- **Prior only.** On the frozen E512 state and 187 held-out experience tasks (positions 513–1071, every 3rd), at
  B = 5k, the current library grammar is the best variant (29 verified, vs 25 for the same corpus without
  abstractions and 14 for the innate prior). So abstractions' share of the prior mass is not the cause.
- **With recognition.** Retraining the recognizer on the same corpus in base (inlined) form, over the base-DSL
  vocabulary, raises verified solves on the same 187 tasks from 28 to 32 in the 50/50 portfolio, and from 30 to 35
  as a single conditioned phase.
- **Abstractions add nothing beyond that.** Keeping abstractions in the unconditioned phase scores 32, the same as
  without them.
- **Interpretation.** A recognizer whose targets are sparse, task-specific abstraction specialisations generalises
  worse from task features than one whose targets are shared base operations.

**Fix L1 (`Config.recog_base=True`, `ws_run.py --recog-base`):**
- The recognition model predicts base-DSL production use: targets come from the inlined corpus, and dreams from a
  base-form prior fitted to the inlined corpus.
- It conditions a base-DSL grammar in the first portfolio phase.
- Library abstractions remain in the unconditioned second phase.
- Everything else is as in the main run.
- Through the learner's own code, on the same 187 tasks, the fix reproduces the dev result exactly (40 solved,
  32 verified).

**Runs:**
- **New:** `L1_main` (main order), `L1_shuf` (the fixed shuffled order already used), `nolib_shuf` (no library,
  shuffled order).
- **Existing:** `main` and `abl_no-library` (main order) and `abl_shuffle-experience` (full, shuffled).
- **Protocol:** stream wake 20k, sleep every 16; checkpoints 0, 128, 512, 1071.
- **Evaluation:** frozen, on EVAL_B and EVAL_C at 5k and 20k (E128 and E1071).

**Primary measure:** verified (corpus-entering) experience tasks in the stream, and EVAL correct at E1071.

**Decision rules** (fixed now):
- **Library safe:** L1 ≥ no-library in both orders on stream verified count.
- **Library helpful:** L1 exceeds no-library by ≥ 5% (relative) in both orders AND EVAL_B + EVAL_C correct at E1071
  is not lower at either budget.
- **Library harmful:** otherwise. Mixed outcomes are reported as mixed.
- **Fix improves on the old design:** L1 > old full design in both orders on stream verified count.

My prediction, recorded before the runs: L1 ≈ no-library (within ±5%), and L1 > old full design. That is, in this
shallow, high-level DSL the library is roughly neutral once recognition is fixed.

The WS1–WS5 hypotheses are re-assessed on `L1_main` as the frozen design. They are reported as DEV and exploratory,
since this amendment follows the first full run.

## Amendment I1 (2026-12-20, before any full invention run): learned growth of the representation

**Dev evidence** (first 128 experience tasks; `INVENTION.md`):
- **v1** (blind proposals): 0 of 24 adopted. 18 of 23 fit none of their own examples.
- **v2** (stated instantiation, sandboxed execution feedback with 2 repair turns, probation pool): 1 adopted.
  - The adopted primitive `n0 (G, D, I) → G` re-stacks objects along an axis by a selectable key.
  - It newly solves 4 experience tasks and 1 EVAL_B task, all in one generator family.
  - The bottleneck is fit: 7 of 48 shown tasks fully matched at the best turn. Each conversation asked one primitive
    to fit three tasks that often follow different rules; feature clusters were single-concept 6 times out of 12.

**Design v3 (frozen for these runs):**
- **As v2, with two changes:**
  1. **Seed-first.** Feedback, and the stop-when-matched rule, concern the cluster's seed task only. The two
     neighbours are shown as optional context.
  2. **Wider probation checks.** Each round, every probation primitive is direct-fit against ALL still-failed
     experience tasks seen so far, not only the new ones.
- **Generality is enforced by adoption, not by the prompt.** A primitive is adopted only when ≥2 distinct failed
  tasks verify on their alternative support sets.
- **Unchanged:** the learner is L1 (`recog_base`); wake 20k; sleep every 16; invention every 32 tasks with R = 4
  clusters, S = 1, 2 repair turns; group `p5inv`, sub-cap $5.
- **Checkpoints and evaluation:** checkpoints at 0, 128, 512, 1071. Frozen CPU-only evaluation on EVAL_B and EVAL_C at
  5k and 20k. No LLM at evaluation.
- **Orders:** main and shuffled.
- **Controls:** the same code and order without invention, i.e. `L1_main` and `L1_shuf` (already run).
- **Sanity run:** a 64-task run is made first. A defect found there is fixed and disclosed; the hypotheses below do
  not change.

**Hypotheses (DEV):**
- **INV1 (experience grows the representation).**
  - In each order ≥1 primitive is adopted.
  - The invention stream's verified experience tasks exceed its control's.
  - "Reach extended" requires ≥10 *attributable* verified tasks per order. Attributable means the corpus program
    calls an invented primitive.
- **INV2 (familiar transfer).** EVAL_B correct at E1071 is ≥ the control's in both orders at both budgets. The number
  of EVAL_B correct answers whose program uses an invented primitive is reported.
- **INV3 (unfamiliar concepts).**
  - EVAL_C correct at E1071 is not below the control's by more than 1 task, in either order at either budget.
  - "Transfer beyond the experienced concepts" requires ≥1 EVAL_C task correct *through* an invented primitive in both
    orders.
- **INV4 (cost of acquisition falls).**
  - In the second half of each stream (positions 536–1071), ≥50% of attributable tasks are solved at wake time by
    already-adopted primitives, i.e. with no model call made for that task.
  - The router's model spend per EVAL task at E1071 is lower than the control's.

**Also reported:**
- model $ per adopted primitive and per attributable task;
- probation waiting times;
- concentration of attributable tasks in generator families (metadata used in analysis only);
- tasks flipped by changed learner state;
- all failures.

## Amendment V (2026-12-20): confirmatory run on the reserved VAL_B / VAL_C (fixed before any VAL run)

Written after the L1 DEV results and before any invention full-run result was seen. VAL_B (48 tasks, familiar
concepts) and VAL_C (20 tasks, unfamiliar concepts) are evaluated **once**.

**What is evaluated:**
- Frozen checkpoints, CPU only, in the same scoring path as the DEV evaluations: `L1_main` E0 and E1071, and
  `L1_shuf` E1071 as a descriptive replicate.
- Budgets: 5k and 20k.
- The memoryless model is run once on the 68 VAL tasks (≈ $0.8, group `p4ca`), for the router view only.

**Confirmatory tests.** Each is a one-sided exact McNemar test on tasks correct on all queries, paired by task. Holm
correction across the tests that are run, at α = 0.05.
- **C1 (familiar):** VAL_B at B = 5k: `L1_main` E1071 correct > E0 correct.
- **C2 (unfamiliar, matched compute):** VAL_C at B = 5k: `L1_main` E1071 > E0.
- **C3 (conditional, invention).** Run only if INV1 is supported in both orders on DEV.
  - Test: VAL_B + VAL_C at B = 20k, `inv_main` E1071 > `L1_main` E1071.
  - Also reported: the number of VAL tasks correct through an invented primitive.

**Descriptive, no test:**
- VAL_C at 20k, non-inferiority (E1071 ≥ E0 − 1);
- coverage;
- the shuffled-order replicate;
- router model spend per task, E0 vs E1071;
- accuracy at matched compute.

**No change after looking.** Whatever comes out, the results are reported as they are. No design change follows a VAL
look without a new reserved set. VAL_C's 20 tasks give low power, and C2 can fail for that reason alone; this is
stated in advance.
