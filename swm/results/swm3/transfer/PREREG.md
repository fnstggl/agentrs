# swm3/transfer: pre-registration (written 2026-12-17, before any transfer-test result of this track)

Question: does accumulated experience make the SAME SWM architecture better at entirely new task families, holding
the underlying models, test-time compute ceilings and available feedback constant? And (revised primary objective,
user, 2026-12-17) can a Generalizable Mechanism Learning (GML) layer, added on top of the unchanged SWM, make
experience transfer at the level of mechanisms rather than solutions?

## 0. Provenance and the experienced state

* Original result: `f200_ours`, Continual-ARC `arc2` seed 0 (`unifyai/continual-arc@1abf1eb`), code at `40ea97c7`;
  results commit `8ebd1c0d`. The CARC learner, stores, sandbox, Anthropic client and driver are byte-identical
  between `40ea97c7` and `swm3/main` `c72fe4a0` (only the read-only `full_report.py` was added): checked with
  `git diff 40ea97c7 c72fe4a0 -- swm/src/swm2/carc swm/experiments/swm3/carc swm/src/swm2/llm_anthropic.py
  swm/src/swm2/sandbox swm/src/swm/llm.py`.
* Settings of `f200_ours`, from its `summary.json` (`settings`): ensemble learner, `claude-haiku-5-5`, K=5,
  min-agree 3, 20 calls per instance, 16,000 tokens per call, 5 purchased examples at most, 2 first
  demonstrations, 10 post-hoc calls, 5 parallel calls per wave, default effort (none sent), no effort escalation,
  split rule `buy`, escalation to `claude-opus-5-5` after 2 dry waves, 3 strong calls, 12,000 strong tokens,
  per-run caps 5.00 / 6.00 USD. Server-side model fallback is off for both models (`run.py: llm._fallbacks =
  False`); this track additionally refuses any reply served by a model other than the one requested.
* The original `final-state.json` (24 helpers, 23 concepts, 24 ensembles per its summary) lives on the Colima VM of
  the user's Mac, which this session cannot reach (no computer attached). It is NOT used. Instead the same stream is
  replayed here, unchanged code and command (`experiments/swm3/transfer/stream_snap.py`, run `f200r_ours`), at a
  cost of about 3 USD. It is a REPLICATION, reported as such, not the original state. Its side benefit: authentic
  intermediate checkpoints (the learner's state before its first action on each newly met family,
  `snapshots/f<families>_i<instances>.json`), needed for the experience-scaling test.

## 1. Budget

Anthropic: cap 200 USD; repository ledger through 2026-12-15: 157.22 USD; nominal headroom 42.78 USD. This track's
single hard cap: **36.00 USD** for every process together (`swm2.carc.budget.SessionBudget`: a worst-case
reservation per call under a file lock; refused when ledger + open reservations + this call would pass the cap).
6.78 USD is kept back for spend the repository ledger may not show.

## 2. Matched frozen evaluation (Phase 1)

The benchmark's own held-out test, `test_schedule("arc2", 0, "held-out", width=1)`: every slot `reset_before`,
one user, the learner restoring its frozen state before every instance (`restore_on_reset=True`,
`learn=False`). This is the benchmark's documented equivalent of the one-round test ("the test is the same at any
width"), and it gives BOTH arms the same code path. The existing `--arm reset` / `--arm ours` comparison is not used:
it differs in width, user index, alias salt handling and restore semantics.

* **Arm A (fresh):** initial state = empty stores. **Arm B (experienced):** initial state = `f200r_ours`
  final state. Everything else identical: models, K, agreement, call and token ceilings, escalation rules, feedback
  and demonstration limits, instances (task id, instance seed), order, alias salt (copied from the stream run into
  both run directories), sandbox.
* Isolation: the SHA-256 of the stores is computed at start and after every reset, and checked before the first
  action on every instance; a mismatch stops the run.
* Every model request and reply is logged (on the container disk only) for the trace analysis.

### Task selection (fixed before any result)
From the 100 held-out tasks of `arc2` seed 0, remove the 8 tasks of the `arc2-smoke` held-out test (used in earlier
design work). Order the remaining 92 by `sha256("swm3-transfer/v1/" + task_id)`. **D** = the first 24 (D12 = its
first 12, the diagnostic batch); **V** = the next 24 (validation; not run until a mechanism is retained on D);
the other 44 are not used by this track. Task ids are never written to the repository (only the hash of each list).

### Samples, models, order of runs
* Haiku-only arms first (no strong model): A and B, R = 2 independent replicates per family (separate runs, same
  instances). D12 first, then the rest of D to 24 (minimum 12 families, maximum 24), unless stopped by an
  infrastructure failure or the cap. No stop on a favourable or unfavourable interim score.
* Then, if affordable, A and B with the original Opus escalation (R = 1) on D.

### Measures (per instance, aggregated per family, then paired over families)
Solved; feedback charge (budget used = charge / 16); first submission correct; examples bought; wrong submissions;
model calls and tokens by purpose; escalations and their cost; sandbox runs; USD; wall time; consistent programs
found; uses of prior knowledge (transfer hits, retrieved programs shown, helpers called by consistent programs).
Primary: paired difference B - A in solve rate (family mean over replicates), with a bootstrap 95% interval over
families and an exact sign test over families with a difference. Secondary: budget used, model calls per instance,
P(a proposal is suite-consistent) per call. Inference budget and feedback budget are reported separately.

## 3. Knowledge-route ablations and the GML layer (Phases 2-4)
Pre-registered in amendments to this file BEFORE each run, after the Phase-1 numbers, each with: hypothesis,
evidence motivating it, arms, and the decision rule. Planned first: (i) a COMPLETE no-knowledge ablation of B (no
rendered knowledge, no related programs, no transfer, AND no helper library in the sandbox namespace), with unit
tests proving every route is closed; (ii) GML Experiment 1: arms A, B, C (mechanism schemas only), D (B + mechanism
schemas), Haiku-only, matched.

## 4. Hygiene
Nothing of the benchmark's task content (grids, programs written for its tasks, prompts, replies, task ids, schedules)
is written to the repository; run directories stay under `/home/user/carc/runs`. Seeds 1 and 2 stay sealed (the
driver refuses any seed but 0). Only count-only summaries, code, tests and this text are committed.

## Amendment 1 (2026-12-17, before any arm-B, C or D result; arm A replicate 1 partly run): GML Experiment 1

Revised primary objective (user, 2026-12-17): learn MECHANISMS, not only solutions. Implementation
(`src/swm2/gml/`, tests `tests/swm2/gml/`): a mechanism schema is an executable, parameterised claim
`infer(pairs) -> params | None`, `apply(grid, params) -> grid`, stated in roles and relations, extracted from each
verified ensemble of the experienced state by Haiku 5.5 (`experiments/swm3/transfer/gml_extract.py`; at most 3 replies
per task, the later ones shown the sandbox failures) and ADMITTED only if, on the origin task's stored suite, the
contract holds and leave-one-out predicts at least 3 of every 4 held-out pairs (memorising code fails this; unit
test). Specificity (how many other stream tasks each schema fully explains) is recorded. On a new task the layer
re-infers each schema's parameters from the new examples (sandbox only), scores how much of the transformation it
explains (`pair_score`: share of changed cells right minus unchanged cells spoiled), ranks by log score + log prior,
adds full explanations as ensemble members, and shows the top 3 with score >= 0.5 to every new conversation (Haiku and
Opus) as callable functions. Everything else of the baseline is unchanged (`GMLCarcLearner` subclasses it; with an
empty schema store it is request-for-request the baseline: unit test).

Arms (all matched as in section 2, Haiku only, D24, R = 2): **A** fresh; **B** experienced SWM (f200r final
state); **C** mechanism schemas only (empty SWM stores + GML); **D** B + GML. Fixed settings: gml_top 3, gml_min 0.5,
members on. Primary contrasts: D - B (does the mechanism layer add to experience?), C - A (do mechanisms alone
transfer?), B - A (does the existing SWM transfer?). Development criterion for retaining GML: D - B solve rate >= +10
points, or >= 25% less charge at no lower solve rate, AND no more model calls; each with its bootstrap interval
reported. With solve rates near the floor, the secondary measure P(a Haiku proposal reproduces every example) is
reported too. Before the paid arms: a free offline COVERAGE analysis on D24's own example pairs (the pairs the
learner itself buys): how many families any schema explains fully / at >= 0.5, and how often B's routes (exact
transfer, related programs) fire. No GML setting is changed after seeing it; if a change is wanted it is a new
pre-registered iteration evaluated on V24.
