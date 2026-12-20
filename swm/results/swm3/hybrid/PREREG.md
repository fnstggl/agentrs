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
