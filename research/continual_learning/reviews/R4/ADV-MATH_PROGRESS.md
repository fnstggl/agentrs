# ADV-MATH progress (Round 4, session 2; CPU 49, 1 thread)

Started 2026-12-08 23:36 UTC.

- [x] Read preamble, README, DIRECTIVE Parts 5-6, RECOVERY, STATUS, SCHEMA, R4 BRIEF, RI, TX (defs), RG Thm 4, THEORY-R2 §7.3/7.11
- [x] Hash check of VCEN frozen predictions (match); freeze timelines of VCEN and VMWM from the agent transcripts
      -> checks/ADV-MATH_freeze_audit.md (+ reconstructed pre-check VMWM §5)
- [x] Read VCEN DESIGN + PREDICTIONS_FROZEN + checks; VMWM DESIGN + App. A + cd_suite.py
- [x] checks/ADV-MATH_on_VCEN_checks.py (C1-C9, ~15 s) -> .out/.json
- [x] checks/ADV-MATH_on_VMWM_checks.py (V1-V7, ~6 min) -> .out/.json
- [x] ADV-MATH_on_VCEN.md written
- [x] checks/ADV-MATH_on_VMWM_burst.py (SYN-MECH prototype, observation-fault bursts; 63 runs, 6.3 min) — DONE
- [x] ADV-MATH_on_VMWM.md, ADV-MATH_KB_ENTRIES.md (C-ADVMATH-1..15, Q-ADVMATH-1..4, D-ADVMATH-1..3)

Status: DONE (2026-12-09). Nothing running.

Resume: if the burst run died, rerun it (resumable: skips keys already in ADV-MATH_on_VMWM_burst.json).
