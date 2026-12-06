# Crucible 5.0 recovery record

Date: 2026-12-06. Performed by the technical lead in worktree `/workspace/agentrs-wt-c5recovered`.

## Result
* Branch `feat/crucible-5-recovered` (pushed to GitHub), immutable tag **`c5-recovered-20261206`** at `7d37da039`.
* Base: `feat/crucible-5-complete` at `629584a22`.
* Merged, in order: c5c/w3b-kcal `5ad942cbd`, sec `52b2e78f5`, qa `275a7d893`, pop `d9c50424a`, soc `fdd710d81`,
  sem `5e8a78443`, econ1 `7078b8c7f`, econ2 `f1fc9ec9b`, rapid `8d7cd2f7d`, obs `aef4bddea` (brings dom2
  `c51f98902` and earlier dom1/dom3), dom1 `838f9cc83`, dom3 `3b4cf133c`, civ `dbc9db4ff`, selfplay `8bf9a3cb7`,
  research `af18147b5`. perf and domfw were already on the integration branch. Verified afterwards: every
  `origin/c5c/w3b-*` tip and the integration branch are ancestors of the recovered head.
* Ancestry confirmed before merging: dom2 is contained in obs; every other wave-3b tip was a leaf.

## Semantic conflict resolutions (code)
| File | Resolution |
|---|---|
| `crucible/src/crucible/sandbox/metering.py` (kcal x sec) | `Memo.bill` keeps kcal's D-80 deterministic-load inputs (`check_ns`, `floor_ns`) and sec's per-lineage anchors (`scope`, `_put` with process-wide and per-lineage bounds) |
| `crucible/src/crucible/sandbox/runner.py` (kcal x sec, x qa) | job bill passes `check_ns` and `scope`; program-load bill also passes `scope`; `_finish` keeps kcal's load/fold/warmup billing and qa's D-82 Crucible 4.0 historical-baseline path |
| `crucible/tests/test_v5_substrate_facts.py` (kcal x soc, x econ1) | scan-based duplicate check (covers C's and F's migrations) plus soc's `aud.aud_item_info` extension assertion |
| `crucible/src/crucible/economy/work.py` (econ2) | econ2's hidden worked-example capture plus the skill-weighted shop search argument |
| `crucible/src/crucible/services/contracts.py` (econ1 x dom2) | canonical population-person id check (`p(0|[1-9][0-9]{0,11})`) |

Append-only documents (`DECISION_LOG.md`, `DEFECTS.md`, `FIDELITY_REGISTER.md`) were merged by section with a
three-way rule against the merge bases (tool: section merge, union only for table rows/bullets, base-stale lines
excluded); defect records changed on both sides keep both sides' fields; every defect JSON block is checked for
validity, duplicate keys and duplicate ids. Two records duplicated by the civ/selfplay merges were repaired
(DEF-A-5 fields, `module:civlinks` row). D-53 keeps the fuller integrated text.

## Integration patches applied
Workstream B's three documented patches (`crucible/docs/v5/workstreams/B.json` integration_notes) in
`test_v5_econ_work.py`, `test_v5_substrate_history.py`, `test_v5_calibration_inworld.py` (commit `7d37da039`).

## Checks run during recovery (CPU only, this machine, /venv/main which lacks several dependencies)
* sandbox/memo tests: same environment failures as the individual tips; one timing-flaky test
  (`test_a_program_that_kills_itself_is_billed_for_its_work`) fails intermittently on every tree.
* acceptance baseline: the 3 failures (4.0 line counts) also fail on the qa tip alone in this environment.
* `test_v5_innovation_needs::test_growing_use_creates_a_supply_need_that_a_new_service_addresses` passes on the
  econ2 tip but fails on every merged state from the qa merge on (and was not seen failing on the integration
  branch): a merge interaction to diagnose in the regression baseline (DEFECTS C6-REC-1).
* The full regression baseline with a provisioned environment is recorded in REPRODUCIBILITY.md when complete.

## Not recoverable (see /workspace/crucible5-audit/CRUCIBLE5_AUDIT.md section 2)
Raw gate outputs and ~25 queued gate jobs from the original machine (container `094d97c94886`), local-only
datasets (online_retail_ii pseudonym key, semantic benchmark data), the Crucible 4 sealed-evaluation salt, the
`crucible5-artifacts-20261126` backup, scratch-only commits `edf7abc0`, `0d94b41b`, `fd972ab`, `d6e49a29`,
`6706518`. No replacement evidence was fabricated.
