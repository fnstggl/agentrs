# REHAB-VERIFY progress (session 2)

Team: REHAB-VERIFY (independent verification of REHAB-A / REHAB-B headline claims). CPUs 53, 96 (<= 2 procs, 1 thread).
Writes: reviews/repro/REHAB-VERIFY_*, reviews/repro/code/REHAB-VERIFY/.

## Log
- start 2026-12-08: read preamble, README, DIRECTIVE Parts 5 (§28, §29, §33) and 6, RECOVERY, STATUS, SCHEMA,
  cam_rehab/A/RESULTS.md, cam_rehab/B/RESULTS.md.

## Done
- Blob audit: 23/23 files of cam_rehab/common/camlive_c8db8c48a byte-identical to c8db8c48a blobs (code/REHAB-VERIFY/blob_audit.json).
- Manifest registered: code/REHAB-VERIFY/MANIFEST.md (23:45 UTC) before any rerun.

- 23:50-23:55 independent code written and validated on BUILDER data: indep_a1.py (logs + own stable rank +
  own CAM gate counterfactual: reproduces 86.5-86.7 % LCL share, alpha 0 100 %, SR 0.29-0.34; 2-3 of 5 refusals per
  seed rest only on argmax agreement), indep_stats_a.py (A2/A4 builder tables reproduced exactly), indep_b2.py (B2
  builder numbers reproduced; gate_info-cam CI = -4.3..+6.4 % of the learning gain), indep_b4.py (own fixed gate
  120/120 agree; lineage false blocks 13/22 default, 10/18 destructive; replay 6/9 rows first-of-run, 1/9 injected),
  indep_b5.py (own loader: builder seed0 predictions byte-equal), indep_b1.py adversarial (10/12 bypasses detected;
  unsealed python RNG + train/eval flag not; rejected tx deep-state equal 3/3), leak_a.py smoke (retrieval: no state change).
  Brief (<30 s) analysis processes ran on 53/96 alongside the lanes.

## Status: COMPLETE (01:35 UTC)
All lanes finished (lane53/lane96 23:45-01:21 UTC; final checks 01:20-01:32). No process of REHAB-VERIFY is running.
- 01:20 A4 fresh 3-5 (10 cells) done -> REHAB-VERIFY_A4.md (nulls reproduce; trunk -0.26 [-1.10, 0.58] fresh, -0.36
  [-0.61, -0.11] pooled).
- 01:25 leak_a rerun with corrected digest (v1 aliasing artefact documented): 0 learned/memory changes 5/5, twins equal.
- 01:30 indep_b1 rerun with corrected digest: 0/3,667 leaves differ; 191/191 rollbacks exact.
- JSONL logs gzipped (builder convention); partial.json duplicates removed; *.pt / *.npz / *.pkl are gitignored.
- Reports: REHAB-VERIFY_{INDEX,AUDIT,A1,A2,A4,B1,B2,B4,B5,KB_ENTRIES}.md; code + raw out in code/REHAB-VERIFY/.
- CPU: ~3.5 CPU-hours total (MANIFEST.md deviation 6).

## Resume instructions (if needed)
Lane scripts are resumable (DONE.json per cell): code/REHAB-VERIFY/lane53.sh, lane96.sh, lane_final.sh <cpu> b1|misc.
Re-analyses: indep_a1.py, indep_stats_a.py, indep_b2.py, indep_b4.py, summarize_b5.py (seconds each).
