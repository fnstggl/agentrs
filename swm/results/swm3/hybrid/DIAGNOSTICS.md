# Hybrid track: diagnostics (2026-12-20)

## Diagnostic 3: selection and ambiguity in the cached memoryless LLM runs ($0; `diag/selection_headroom.py`)
Every program the model wrote in four memoryless ConceptARC-100 runs (161 task-runs, 4.3 candidates each) was
recovered from the call logs and re-executed on the demonstrations and the 10 test queries (evaluator only).

| quantity | task-runs |
|---|---|
| a demonstration-verified candidate was generated | 124 (77%) |
| SELECTED program correct on all 10 queries | 83 (52%) |
| ANY verified candidate correct (perfect selection, best-of) | 91 (57%) |
| verified candidates exist, but none is correct | 33 (20%) |
| no verified candidate | 37 (23%) |
| ambiguous: ≥ 2 verified candidates with different test outputs | 18 |

**Reading.**
- The selection headroom within generated candidates is 8 task-runs (5 points).
- The dominant losses are in GENERATION:
  - 37 task-runs produce no demonstration-consistent hypothesis;
  - 33 produce only hypotheses that fit the 3 demonstrations but misgeneralise, so no correct hypothesis was ever
    generated.

Better ranking among the model's own candidates cannot be the main lever. A system must generate DIFFERENT, better
hypotheses.

## Phase 1: verification of the eight suspected failures (independent agent; `PHASE1_VERIFICATION.md`)
The amendment-13 numbers re-derive exactly. Main findings:

**Representation (architectural).** 35% of all ConceptARC-100 tasks (29% of the stream) can never be decomposed as
"objects that change + an action": pure additions, or every object changing. All 33 cheap solutions came from the
other tasks.

**Transfer ceiling.** Even with every learned part available, a selection AND an action from another task transfer
robustly to only 11 of 150 stream tasks. Learned parts were never parameterised (67/67 have empty domains). Lifting
literals adds 3 robust rules but multiplies chance fits (48 → 270).

**Credit assignment.** 52% of action failures were selection failures. 29 of 43 "reliable" parts were reliable only on
their own task, and only 10 of 30 reliable predicates work robustly on another task.

**No learning from failure.** Failed narrow attempts were 82% of narrow spend and left nothing behind. Fallback
programs and near-misses were discarded.

**Search.** Harmless at ≤ 70 parts. With a 107-part union library, first-found rules are right on 20 tasks vs 31 for
the best, and robustness on alternative demonstrations restores precision.

**Engineering.** Real but small, worth about 1 task:
- calibration blame in both directions;
- predicates bypassing the agreement gate;
- orphan predicates;
- 10 vs 2 test inputs shown in fallback prompts;
- incremental, capped reliability records.

No sandbox errors, concurrency flips or leakage were found.

## Bottleneck ranking from Phases 1-2 (before the new architecture)
| bottleneck | evidence | headroom |
|---|---|---|
| A. Representation | 35% of tasks are outside the old decomposition; the LLM generates no consistent hypothesis on 23% of task-runs | large |
| B. Abstraction acquisition | parts are task-specific and unparameterised; robust cross-task transfer reaches 11/150 | large |
| G/C. Hypothesis generation | 20% of task-runs produce only misgeneralising hypotheses | large |
| D. Selection among generated candidates | best-of vs selected: 5 points | small |
| F. Credit assignment | wrong half the time, but the measured effect is ~1 task | small now |
| E. Execution / engineering | no errors, no flips | negligible |
