# BMRE stage 1 — integration note (not wired in)

`swm2.revision` is a self-contained, LLM-free package. Nothing in the CARC learner, the consolidation engine or the
runtime imports it; this note says where it would plug in and what is still missing.

## What it reuses

* `swm2.consolidation.model.diagnose` / `evaluate` / `Claim`, `swm2.consolidation.evidence.EvidenceStore` and
  `swm2.knowledge.schema.Scope` — called unchanged by `legacy.py` (the baseline adapter only).
* `swm2.wm.calibration.calibration_error` — ECE in the benchmark metrics.
* Nothing else: the `wm` program/hypothesis machinery models action transitions of tool-using agents (a different data
  shape), so the mechanism classes here are new and small. The prequential discipline (predict, seal, then observe) is
  the same as `swm2.wm.prequential`.

## Where it would sit

1. **Evidence.** `EvidenceLog` needs per-case inputs, the sealed prediction of the active rule and the feedback source.
   In SWM this is one consolidation `Observation` plus the knowledge entry that was served; the source would be the
   feedback channel (user, grader, tool result). The fold bit must be assigned when the case is logged.
2. **Incumbent.** An SWM rule entry with a machine-checkable claim becomes a `Mechanism` (threshold / categorical rule
   with a calibration posterior). Entries without a checkable claim cannot be revised by this engine.
3. **Decision.** `BMRE._checkpoint` would replace the fixed-order `diagnose()` call inside the consolidation pass; the
   mapping of actions is: `add_exception` -> a `where_not` constraint plus a child entry; `new_version` -> close the
   entry's validity window (`valid_to_t = t0`) and write the new version (`valid_from_t = t0`), which SWM already
   supports; reactivation -> reopen a retired version (the registry's activation timeline maps onto SWM's
   `restore`); `downweight_source` -> a per-source reliability record (SWM has no such record today); `mark_latent`
   -> SWM's `latent_condition`; `abstain` -> keep the entry, flag it.
4. **Registry.** SWM keeps history as retired entries with `superseded_by`; `registry.Registry` is the same idea with an
   explicit activation timeline. A port would store the timeline in the entry metadata.

## Not done / known gaps

* Hypothesis grammar: single-feature thresholds and categorical rules, single-predicate exceptions, global or
  per-source corruption, two-state latent switching. Conjunctions, context-keyed corruption and non-threshold
  mechanisms go to `unknown` or are mis-attributed (see results, hard family).
* Segments reset at every committed regime change, so evidence for a hidden variable that shows itself as repeated
  flips is lost across segments.
* Probes are assumed to be answered by a reliable audit channel at the current time.
* Cost: pure Python, ~0.3–1.5 s per 400-case stream; fine offline, too slow for per-step use inside an agent loop
  without incremental proposal caching.
