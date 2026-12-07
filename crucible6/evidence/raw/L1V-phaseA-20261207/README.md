# L1-V Phase A (D6-68), 2026-12-07: DEVELOPMENT DATA ONLY, not evidence

* Results and gate outcome: `crucible6/docs/status/EL_L1V_proposal.md` section 11.
* Data: evaluations on the level-0 PILOT validation pool (never sealed).
* Full raw outputs: `/workspace/crucible6-runs/l1v-phaseA/` and `/workspace/crucible6-runs/l1v-pilots/`, archived as the GitHub pre-release named in section 11.
* Checksum note: each `pilot.log` gained its final line `done` AFTER that run's SHA256SUMS was written. `head -n -1 pilot.log` matches the recorded sha256 in every run. The script now writes the final log line first.
