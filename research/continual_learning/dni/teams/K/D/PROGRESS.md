# K-D progress (adversarial critic of Team D's T2-TAPE + EGL) — CPU 55 only, one run at a time

Brief: `PROMPT.md` (verbatim). Deliverable: `CRITIQUE.md`.

## Stage log
1. Read D's primary artefacts (t2tape.py, harness.py, controls.py, TIER2.md, egl.py, geometry.py, run_t2.py,
   PROPOSAL_D1.md, SYNTHESIS.md, FAILED.md, PROGRESS.md, LOG.jsonl team-D records). Done.
2. `recompute.py` -> `recompute_output.txt`: headline numbers from D's raw JSON; growth-path census. Done.
3. `kshot.py` (PID 297873, log `logs/kshot.log`, out `runs/kshot_calib.json`): rerun D's EGL through D's harness,
   TableEGL (`table_egl.py`, no network), held-out vs k in {1,2,4,8}, true-table identifiability ceiling. Seeds 0-4.
4. Neural controls: `icm.py` + `run_icm.py`.
   - Pilot matched: done.
   - Privileged diagnostic: done, PID 324315, LOG c5f4957d887a.
   - Matched + augmentation: killed, see FAILED K-D-F2.
   - Matched v2, 3 seeds: PID 348028, `logs/icm_matched_v2.log`.
   - Matched v2, 3 seeds: done, LOG ca2212881385.
   - `cmod.py` + `run_cmod.py`: smoke test, then full run (PID 388537), LOG 5532e1e0e553.
8. CRITIQUE.md written. Final report sent to the coordinator. No background processes left running.
5. Curriculum stress test `t2_newfirst.py` + `run_newfirst.py`: done, PID 319261, LOG 7b4965e09491 / 8ae09eb3aae9 /
   fa5888f8aee9.
6. TableEGL and the EGL rerun recorded: LOG c41428d87775 / 0d05ca9494b2.
7. `grad_check.py`: zero first-order signal through balanced permutive rules. Done.

## How to resume
`PYTHONPATH=src:. taskset -c 55 /workspace/venvs/clr/bin/python -m dni.teams.K.D.<script> ...` from the research root
with the four *_NUM_THREADS=1 variables. PIDs started are recorded in `logs/*.pid`.
