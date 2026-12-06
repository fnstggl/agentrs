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

### C6-REC-2 (high, open): Crucible 5 learner jail can read the Crucible sources (incl. reference solvers)
* area: legacy isolation, `crucible/src/crucible/sandbox/learnerhost.py:326-330`
* summary: the learner jail mounts the repository `src` read-only; reference solvers in `economy/needs.py` are
  readable by an untrusted learner. MASTER_SPEC Part 20 requires an immediate fix.
* owner: WS-O
