# ADV-CAM progress (Round 4, session 2)

CPU 97, 1 thread. Designs: VMWM (SYN-MECH), CRISP (SYN-WILD). Write scope: reviews/R4/ADV-CAM_*, reviews/R4/checks/ADV-CAM_*.

## Done
- Read preamble, BRIEF, README, RECOVERY, STATUS, SCHEMA, DIRECTIVE §6/§30/Part 6.
- Read VMWM DESIGN.md (all), CRISP DESIGN.md + PREDICTIONS.md (all), CAM audit (summary, §1, §3-§6, §11),
  REHAB-A INTERFACE/PROGRESS/RESULTS §0-§3 + envs.py, REHAB-B README/RESULTS, REX §7.
- CAM source at c8db8c48a read via git show (scratchpad copies only): contracts.py (Quantity / OutcomeQuery /
  OutcomeKind / VerifiedOutcome), predict/world.py header, predict/lcl.py header (probe/experiment channels),
  Quantity producers (agent.py, harness/discord.py).
- Hashes recorded (no frozen hash was given by either design): VMWM DESIGN.md 59616ed5…, CRISP PREDICTIONS.md a915e7ab…,
  CRISP DESIGN.md 9e57ef08… (all committed: 2c741a9da, a687526b7).

## Next
- checks: VMWM cost, VMWM rare-count stream (SYN-MECH VMWMCore, read-only import), CRISP cost, CRISP CAM-like binary
  stream (SYN-WILD Crisp0b, read-only import).
- write ADV-CAM_on_VMWM.md, ADV-CAM_on_CRISP.md, ADV-CAM_KB_ENTRIES.md.

## ~23:58 UTC
- DONE checks/ADV-CAM_on_VMWM_cost.py (1.3 min): per-step cost/state at CAM-like dims -> .json/.out.
- DONE checks/ADV-CAM_on_VMWM_rare_counts.py (1.2 min): SYN-MECH VMWMCore on zero-inflated count streams -> .json/.out.
  Stationary rare counts clean 5/5; silence -> false drift episode at t=434 in 5/5; onset detection 540-777 steps vs RLS 15-178.
- DONE checks/ADV-CAM_on_CRISP_cost.py (0.4 min) -> .json/.out.
- RUNNING (background, CPU 97) checks/ADV-CAM_on_CRISP_cam_stream.py, resumable per-run JSON in
  checks/ADV-CAM_on_CRISP_cam_stream_runs/, log checks/ADV-CAM_on_CRISP_cam_stream.out. R1 first 6 runs: CRISP-0b RF
  frozen by a zero band in 2/3 seeds; W0 learns 3/3.
- NEXT: write ADV-CAM_on_VMWM.md (drafting now), ADV-CAM_on_CRISP.md after the stream check, KB entries.
- [~00:00 UTC] ADV-CAM_on_VMWM.md written (final). ADV-CAM_KB_ENTRIES.md (VMWM part) written. ADV-CAM_on_CRISP.md drafted;
  R1/R3 tables pending the stream check (21/36 runs done). CPU used so far ~12 min of checks.
- [~00:03 UTC] DONE checks/ADV-CAM_on_CRISP_cam_stream.py (36 runs, ~15 CPU-min incl. the first 6; two learners dropped
  for budget before their cells ran). ADV-CAM_on_CRISP.md final (R1/R2/R3 tables), KB entries final
  (C-ADVCAM-1..13, Q-ADVCAM-1..4, D-ADVCAM-1..2). Total check CPU ≈ 18 min on CPU 97. Nothing running.
- Verified: no file written outside reviews/R4/ADV-CAM_* and reviews/R4/checks/ADV-CAM_*; SYN-MECH / SYN-WILD / X3 dirs
  unchanged (prototypes imported read-only with bytecode disabled).
- NEXT: hand-back to coordinator.
