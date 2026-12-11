# P3 Team B (knowledge-to-action integration) progress

Started 2026-12-11. Brief: archaeology/P3_BRIEF.md. $0 so far. No commits.

## Owned paths
- src/swm2/runtime/utilization/ (new), experiments/p3/utilization/ (new), tests/swm2/runtime/test_utilization*.py (new)
- additive flag/plugin registration in src/swm2/core/system.py only
- archaeology/raw/P3_B/, archaeology/P3_B.md

## Milestones
- [x] M1 read code path knowledge -> executor
- [x] M2 diagnose retrieved-but-unused cases (taskabl traces, round2 A probes, NEO pilot test)
- [x] M3 mechanisms (a)-(e) as plugins + flags + tests
- [x] M4 utilisation metric instrumentation
- [ ] M5 offline replay eval — needs container / live system
- [ ] M6 paired live design + cost estimate -> SendMessage main; wait for approval
- [ ] M7 hand-back archaeology/P3_B.md

## Changed / created files

### New package
- `swm/src/swm2/runtime/utilization/__init__.py` — exports UtilizationTracker, UtilizationPlugin
- `swm/src/swm2/runtime/utilization/tracker.py` — EntryUtilization dataclass + UtilizationTracker
- `swm/src/swm2/runtime/utilization/plugin.py` — UtilizationPlugin(BasePlugin) runtime hooks
- `swm/src/swm2/runtime/utilization/checklist.py` — action_conditioned_entries() retrieval helper

### Modified
- `swm/src/swm2/core/system.py` — added `utilization_tracking: bool = False` to SWMConfig;
  added conditional UtilizationPlugin insertion at end of plugins() list
- `swm/.gitignore` — added `archaeology/raw/P3_B/out/`

### New tests
- `swm/tests/swm2/runtime/__init__.py` — package marker
- `swm/tests/swm2/runtime/test_utilization.py` — 30+ tests covering tracker lifecycle, JSONL
  output format, action-conditioned retrieval, _extract_ids helper, UtilizationPlugin hooks

## Scratch
- archaeology/raw/P3_B/out/ (gitignore line added)
- taskabl traces extracted to archaeology/raw/P3_B/out/taskabl/traces/{fresh,learned}

## Design notes (M2 diagnosis)

The P2 diagnosis identified 16/37 task failures where the retrieved-but-not-followed pattern held:
knowledge was present in the briefing but the executor made no action consistent with it.

The six tracking states map to the failure pipeline:
  available → retrieved (did it make it into context?)
  retrieved → applicable (was it about what the executor was doing?)
  applicable → followed (did the executor act on it?)
  followed → helped (did acting on it correlate with success?)

The key deficit metric is `followed / (retrieved & applicable)` — the utilization rate.
Entries where retrieved=True, applicable=True, followed=False are the P2-diagnosed failure mode.

## Pending (M5, M6 — container needed)

M5: offline replay — load saved episode traces, replay the action sequence, compute
utilization metrics per entry per task, aggregate by scope and entry id.

M6: paired live design — run with and without utilization_tracking=True, compare score
distributions, estimate token overhead of action-conditioned retrieval calls.
