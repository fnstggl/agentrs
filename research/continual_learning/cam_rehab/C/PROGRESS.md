# REHAB-C progress (session 2; CPUs 100-103, 1 thread per process, <= 4 processes)

Workstream: CAM Live learning rehabilitation phase 2 (DIRECTIVE Part 6 items 6 and 10; Part 5 §30 Stages B-F).
Write scope: cam_rehab/C/, results/cam_rehab/C/, experiments/CAM-REHAB-C*/, tests/test_cam_rehab_c.py.

## Log
- read preamble, README, DIRECTIVE Part 5 §27-30 + Part 6, RECOVERY, STATUS, SCHEMA; REHAB-A RESULTS / FAITHFULNESS /
  INTERFACE v1.2 + code; REHAB-B RESULTS / README / code; SYN-SIMPLE §0-1, §4, §7; SYN-MECH §0-1, §6-8.
- coordinator message (after ADV-CAM R4, reviews/R4/ADV-CAM_on_VMWM.md read): withhold family label, mech_gated arm,
  retrieval + REX in every item-10 comparison, >= 20 seeds for decisive comparisons, LabWorld test bed, VMWM write
  paths in the operator, stretch-of-zeros / rare-binary condition. All incorporated BEFORE registering C1 / C2 (C0's
  manifest lists them too; C0 ran after registration).

## Done
- code: cam_rehab/C/rehab_c/ — tasks.py (markov / recurring / delayed / silent_rare / sparse on REHAB-A's evaluator,
  family label withheld), labtask.py (CAM's LabWorld through CAM contracts; byte-identical copy in
  cam_rehab/C/labworld_c8db8c48a, blob 946eba5f), rehab.py + agents_c.py (rehabilitated CAM: operator, info gate,
  versioned analytic head, lineage gate; cam_live / cam_frozen with param_init evaluation policy), rex.py (REX-CAM),
  mechagent.py (mech / mech_gated on RES-E MechLearner, operator-governed), mechgate.py (C0), harness_c.py.
- smoke: REX (v)/(vi) bitwise on a smoke cell; governed rehab op-log chain intact; LabWorld target = CAM's default 30
  (random success 0.17-0.92 per world, oracle 0.83-1.0, dev seeds 0-5); silent_rare random success 0.06-0.19.
- CAM-REHAB-C0 registered (00:10Z) and run: PASS on recurring, delayed, silent_rare, labworld; FAIL on markov.
  The statistic is not specific: MechLearner reports 11-77 version switches per 120-episode stream even on stationary
  mechanisms (markov 11/27/0, silent_rare 31-41, delayed 0-23); ground truth: only recurring (and labworld's single
  change) are non-stationary. Per the registered rule, mech arms run on the 4 passing tasks.

- CAM-REHAB-C1 registered 00:15Z (mech / mech_gated on the 4 C0-passing tasks; priority groups), CAM-REHAB-C2
  registered 00:19Z. tests/test_cam_rehab_c.py: 11 pass (CPU 103, ~85 s).
- deviation recorded: retrieval cells failed at the end-of-run resources() call (REHAB-A's RetrievalAgent has none);
  accounting-only wrapper added; failed cells rerun.

## Running (restarted 00:41Z with a revised priority; deviation recorded in the registry)
- lanes `cam_rehab/C/scripts/run_lane2.sh <cpu> [c2]`: CPUs 100, 101 -> C1 groups 1, 7, 9, 8, 10, 4, 11 (then the rest);
  CPUs 102, 103 -> C2 first, then the same C1 order. Logs cam_rehab/C/logs/lane2_<cpu>.log. Resumable: rerun the
  same command after an interruption (DONE cells skipped, stale locks taken over).
- measured cost: governed rehab ~470 s, cam_live 180-260 s, mech 160-190 s, rex 40 s, retrieval 7 s per C1 cell.
- seed-0 sanity (C1): cam_live's executed (ordinary) policy equals its param_init policy on markov / recurring (alpha
  ends at 0); REX's executed policy is not (it earned authority on markov).

- 01:40Z coordinator corrections after REHAB-VERIFY (reviews/repro/REHAB-VERIFY_INDEX.md read): operator now also
  seals process-global python / numpy RNGs and module train/eval flags (test added, 12/12 pass); raw returns reported
  with every normalised number; markov split dev families 0-4 vs new families; group 4 and C2 extended to 6 seeds;
  REHAB-A's +0.94 / +0.55 not used as premises. Deviations recorded in the registry (C1, C2).

- 03:05Z group 1 (all decisive arms, seeds 0-4) complete. Registered equivalence check: rehab governed vs
  ungoverned on markov seeds 0-4 -> evaluation results and final weight digests identical 5/5 (seeds >= 5 run
  ungoverned as registered). A2 cross-check: cam_live with REHAB-A's exact evaluator reproduces A2's held-out success
  at every checkpoint 5/5 seeds (ordinary and learned) — same code, so this is determinism, not independent science.
  C2: 20/24 cells (seeds 0-4) done; seed 5 runs after the C1 queue.

## Next
1. when lanes pass their group lists: retry pass for failed cells (`c1_usefulness.py --groups 1,2,3`)
2. analyze_c1.py / analyze_c2.py (written, tested on smoke data); make_report.py -> results/cam_rehab/C/REPORT.md
3. KB_ENTRIES.md

## Coordinator notes (the REHAB-C agent ended on an API error at ~05:30Z; lanes continue unattended)
- 05:53Z: 4 extra lanes started on CPUs 52 54 55 97 (freed by Round 5): `c1_usefulness.py --groups 8,10,4,11`
  (logs cam_rehab/C/logs/lane4_<cpu>.log). Operational only: same registered queue, cells shared through the
  existing cell locks; no change of design. The coordinator runs analyze_c1 / analyze_c2 / make_report at the end.
- 06:40Z: 2 more lanes on CPUs 98 99 (REHAB-C-VERIFY finished); same command, logs lane4_<cpu>.log.
