# P3 Team A (knowledge acquisition) progress

Started 2026-12-11. Brief: archaeology/P3_BRIEF.md. $0 so far. No commits.

## Status
- [x] Step 1 evidence-to-knowledge audit
- [x] Step 2 learner variants (src/swm2/learner/variants/)
- [ ] Step 3 offline replay comparison + pilot proposal

## Milestone M1 — Evidence-to-knowledge audit analysis (DONE)
P2_diagnosis_live_AE.md §5 recommendations 1-6 analysed:
1. Budget trigger (turns ≥ 50 % and 0 writes → fire L1) — implemented
2. Abstraction/dedup gate (write_policy="enforce" wired into SWMConfig) — implemented
3. Evidence discipline (min_support_episodes=2) — ALREADY EXISTS in hygiene.py POLICY_DEFAULTS; no change needed
4. Credit assignment (outcome_gate) — ALREADY EXISTS in hygiene.py; no change needed
5. L1 gate: suppress shape/count surprises of successful actions — implemented
6. Checklist briefing (top-N procedural rules as numbered list at briefing top) — implemented

## Milestone M2 — Variants implemented (DONE)
Files changed:
- swm/src/swm2/learner/budget_trigger.py          (NEW) budget-burn L1 trigger function
- swm/src/swm2/knowledge/checklist.py             (NEW) checklist_prefix() for procedural rules
- swm/src/swm2/learner/levels.py                  InTaskLearner: suppress_success_shape flag + gate logic
- swm/src/swm2/core/system.py                     SWMConfig: enforce_write_policy, l1_suppress_success_shape,
                                                  checklist_mode flags; wired into SWMv2 init and plugins()
- swm/src/swm2/core/plugins.py                    KnowledgePlugin: checklist_mode param + brief() prepend
- swm/tests/swm2/learner/test_p3a_acquisition.py  (NEW) unit tests (fake models, no live calls)
- swm/tests/swm2/learner/__init__.py              (NEW) package marker
- swm/tests/swm2/learner/conftest.py              (NEW) sys.path fixture

All changes are additive behind config flags (defaults preserve existing behaviour):
  - enforce_write_policy=False (default)
  - l1_suppress_success_shape=True (new, enables the new gate; existing gate on successful reads unchanged)
  - checklist_mode=False (default)

## Milestone M3 — Mechanism entry nudge (DONE, 2026-12-10 session 2)

Root cause of criterion A FAIL in round 2: learner never wrote "mechanism" kind entries despite 4 WM hypotheses
in material. The L2_INSTRUCTIONS mentioned mechanism entries but the learner defaulted to fact/question.

Fix (additive, no config flag needed):
- `build_material` now appends a nudge after the WM rules section listing hypothesis IDs that have no mechanism entry.
- Also flags mechanism entries whose hypothesis was mispredicted (potential supersession candidates) when surprises list hypothesis_ids.
- Files changed: `swm/src/swm2/learner/levels.py` (build_material function)
- Tests added: `TestMechanismEntryNudge` and `TestSupersessionNudge` in `tests/swm2/learner/test_p3a_acquisition.py`
- All 220 tests pass (swm2/, excluding AB/appworld/skills containers)

Expected impact:
- Criterion A: "mechanism" kind should now appear in every stream where WM hypotheses are live
- Criterion F: when mechanism entries' hypotheses are surprised, the learner sees explicit revision candidates

## Milestone M4 — Offline replay comparison + pilot proposal
Requires live pilot run; coordinator approval needed. Leave blank until then.

## Scratch
- /tmp/claude-0/s/037109926040/scratchpad/p3a/ (extracted traces, copied git repos)
