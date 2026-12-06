# Crucible 6.0 defect register

Format: one entry per defect: id, severity (critical/high/medium/low), status (open/fixed), area, summary, owner,
evidence, fix commit and regression test when fixed.

### C6-REC-1 (medium, open): innovation-needs test regresses on the merged Crucible 5 tree
* area: legacy recovery (crucible/src/crucible/innovation, economy)
* summary: `tests/test_v5_innovation_needs.py::test_growing_use_creates_a_supply_need_that_a_new_service_addresses`
  expects the supply need to reach status `resolved`; on every merged state from the qa merge (`855c1a47a`) onward it
  stays `addressed`. Passes on the econ2 tip alone. Likely a dynamics interaction (D-80 cost model or sandbox
  metering changes shift service capacity timing). To be diagnosed in the WS-A regression baseline.
* owner: WS-A

### C6-REC-2 (high, FIXED): Crucible 5 learner jail can read the Crucible sources (incl. reference solvers)
* area: legacy isolation, `crucible/src/crucible/sandbox/learnerhost.py:326-330`
* summary: the learner jail mounts the repository `src` read-only; reference solvers in `economy/needs.py` are
  readable by an untrusted learner. MASTER_SPEC Part 20 requires an immediate fix.
* owner: WS-O
* fixed: d577b7457 (c6/o-legacy), merged into feat/crucible-5-recovered; record DEF-O-31 in crucible/docs/v5/DEFECTS.md;
  regression tests crucible/tests/test_v5_learner_jail_sources.py (8; 4 fail on the unfixed base). The jail now sees
  a root-owned copy of a self-contained client SDK (+ two control modules), a filtered site-packages view, and the
  host refuses to start if any jail path would expose the package or the repo.

### C6-REC-3 (high, FIXED): research/v5/hosted.HostedLearner jail still exposed the whole source tree
* area: legacy isolation, crucible/src/crucible/research/v5/hosted.py (same pattern as C6-REC-2)
* fixed: d2d8438b9 on feat/crucible-5-recovered (DEF-O-32): shared SDK-only learner jail, one uid per hosted learner

### C6-REC-4 (high, FIXED): experience.remote.evaluate ran the learner unjailed as the evaluator's uid
* area: legacy isolation, crucible/src/crucible/experience/remote.py
* fixed: d2d8438b9 on feat/crucible-5-recovered (DEF-O-33): learner runs in LearnerHost under a separate uid; fails closed
  without the jail; before the fix the learner read the sealed salt and 529 /proc entries, after: none
