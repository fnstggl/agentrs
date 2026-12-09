# REHAB-C-VERIFY progress (CPUs 96, 98, 99 from ~06:00Z — coordinator widened the lane; <= 3 processes, 1 thread each)

Reviewer of REHAB-C claims (brief: coordinator message, 2026-12-09 ~05:40 UTC). Write scope:
reviews/repro/REHAB-C-VERIFY_*.md, reviews/repro/code/REHAB-C-VERIFY/, results/cam_rehab/VERIFY-C/, experiments/CAM-REHAB-VC*/.
Hands off REHAB-C's running lanes (pids 2726229-2726242 at 05:43Z, CPUs 100-103): never signalled, never written to.

## Log
- 05:43Z read preamble, README, DIRECTIVE Parts 5-6 (relevant sections), RECOVERY, STATUS, kb/SCHEMA, REHAB-VERIFY_INDEX,
  REHAB-C REPORT.md + PROGRESS.md.
- 05:49Z fidelity phase (REHAB-C cells recurring/mech/5, delayed/mech/5, recurring/retrieval/5 through my runner,
  in-process, final evaluation only): 3/3 bitwise equal to REHAB-C's last checkpoint; 18-20 s per mech cell.
- 05:50Z CAM-REHAB-VC1 registered (experiments/CAM-REHAB-VC1/, own registry experiments/CAM-REHAB-VC/REGISTRY.jsonl,
  manifest sha b75d24e4...); 20 fresh seeds 100-119. 05:51Z lane vc_lane.sh started on CPU 96.
- 05:51Z rederive_c1.py (independent C1 re-derivation): REHAB-C numbers reproduce exactly; pairing verified.
- ~06:00Z coordinator: lane widened to CPUs 96, 98, 99 (<= 3 concurrent, 1 thread). CPUs 52, 54, 55, 97, 100-103 are
  REHAB-C lanes, 48-51 R6-CONFIRM: not touched.
- 05:56Z CAM-REHAB-VC2 registered (REX fresh seeds + claim-5 fresh-process spot check); CPU 99. 05:57Z persistence:
  (v), (vi) bitwise 3/3; (vi-b) memories emptied changes 93-325 of 465-539 decisions. 06:05Z REX 60/60 cells.
- 06:05Z leak_audit.py: family constant; regime id in EVALUATION episode ids; training regime decodable (120/120).
- 06:06Z indep_c2.py: C2 numbers exact; registered single-origin MSD exponent 0.86 [0.70, 1.03] vs implemented 1.33.
- 06:08Z adv_operator.py: global RNGs + mode flags sealed; rehab ctx / retr memories, store, model_init NOT sealed.
  pytest subset of tests/test_cam_rehab_c.py: 5/5 pass.
- 06:13Z c0_fresh.py (families 40-44): stationary 0-4 switches, 0/10 false recurrence; recurring 3/5 pass.
- 06:14Z VC1 primary + secondary complete (240 cells); recurring SUPPORTED, delayed BOTH CONTRIBUTE by the registered
  rule, but mech - pridge +0.01 [-0.06, 0.08] on delayed.
- 06:16Z CAM-REHAB-VC3 registered (follow-up after VC1 read): recency-window controls on CPU 98.

## Running
- nothing (all reviewer processes finished by 06:27Z; no RUNNING.lock / FAILED.json under results/cam_rehab/VERIFY-C)

## Next
- DONE. Entry point: reviews/repro/REHAB-C-VERIFY_INDEX.md; KB proposals: REHAB-C-VERIFY_KB_ENTRIES.md.
- Possible follow-ups (not run): goal-learning variant of the planner (Q-RCV-1); two-version routed ridge (Q-RCV-2);
  fresh-seed reruns of cam_live / rehab; C2 on fresh seeds once REHAB-C's lanes finish.

## Log (continued)
- 06:22Z VC1 optional markov phase done (100 cells): mech - kNN retrieval -0.16 [-0.24, -0.07]. VC2 markov pairs done:
  REX fails Level 6 on all tasks / policies on fresh seeds.
- 06:20Z VC3 done (80 cells): recency ridge matches mech in r1, loses by +0.39 in r0.
- 06:21Z adv_operator2: NIG write detected (mech); archive content write NOT detected (rehab); ctx write moves p_ctx 0.50.
- 06:26Z registry: completed events VC1 / VC2 / VC3 + one VC1 scheduling deviation.
- 06:30Z reports written: INDEX, MECH, STAGEF, LEAKS, REXPERSIST, C2DRIFT, C0, OPERATOR, KB_ENTRIES.

## Resource-rule notes
- 05:51Z rederive_c1.py (JSON parsing, ~2 min) shared CPU 96 with the VC1 lane (2 processes on the 1-CPU lane).
- ~06:17Z c0_reread.py (~1 s JSON read) ran on CPU 98 while 3 reviewer processes were active (4 for ~1 s).
Both were light read-only analysis jobs; no other lane CPU was used.
