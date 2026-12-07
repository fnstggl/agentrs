# M3 (B)(i) behaviour-cloning capacity diagnostic, 2026-12-07

**DIAGNOSTIC, NOT TRACK A EVIDENCE.**
* These clones, their data and their weights never initialise, warm-start or distil into any Track A learner.
* They are never an L-test arm. This follows lead D6-58 (Track D rule).

* Plan, amendment and result: `crucible6/docs/status/EL_M3_pilots.md`.
  * Section 13 is the plan, committed before the run at fc1ab0e5c.
  * The D6-60 amendment is at b510d637b, and its addendum at 047c5f874.
  * Section 14 is the result.
* Code: `crucible6/scripts/m3_bc_diagnostic.py`, `crucible6/scripts/m3_bc_run.sh`, `crucible6/tests/test_m3_bc_isolation.py`.
* Raw run: `/workspace/crucible6-runs/m3-pilots/bc/`.
  * The checkpoints are in the GitHub pre-release named in section 14.
  * The teacher arrays (train/ and val/, about 4 GB of float16) are deterministic and regenerable with `m3_bc_diagnostic.py collect`, so they are not archived. Their sha256 values are in `data_MANIFEST_*.json`.
