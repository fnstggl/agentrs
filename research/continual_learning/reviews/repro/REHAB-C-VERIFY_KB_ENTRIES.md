# REHAB-C-VERIFY proposed KB entries (format kb/SCHEMA.md; the coordinator merges)

Scope of every [EMP-ours] below: REHAB-C's research copies and controlled tasks (CPU, research scale), reviewer code in
reviews/repro/code/REHAB-C-VERIFY/, fresh seeds 100-119 (families 40-59) unless stated, n = 20 seeds per task, paired
95 % t-intervals of Δ normalised return (raw return agrees unless stated). Experiments registered in
experiments/CAM-REHAB-VC1 / VC2 (before running) and VC3 (follow-up, registered after VC1 was read).

## kb/claims.md

- [C-RCV-1] REHAB-C's mech Level-6 contrasts replicate on 20 fresh seeds: mech - kNN value retrieval +0.25 [+0.13, +0.37]
  (recurring) / +0.40 [+0.23, +0.57] (delayed); mech - mech_reset +0.25 [+0.12, +0.38] / +0.34 [+0.21, +0.47]; mech_reset
  is a uniform-random policy (zero model -> constant U) — [EMP-ours] CAM-REHAB-VC1, reviews/repro/REHAB-C-VERIFY_MECH.md
- [C-RCV-2] On delayed, mech's advantage over kNN value retrieval is the hand-coded goal parse + particle planner, not
  MechLearner's statistics: the same planner with one global linear ridge dynamics model equals mech (+0.01 [-0.06,
  +0.08]); with a memory-only kNN transition store it recovers 0.59 [0.26, 0.80] of the advantage and itself passes
  REHAB-C's Level-6 criterion (+0.17 vs its reset, +0.24 vs kNN value retrieval) — [EMP-ours] CAM-REHAB-VC1
- [C-RCV-3] On recurring, regime-pooling dynamics models in the same goal-parse planner gain nothing over kNN value
  retrieval (kNN +0.01, ridge -0.00, history-keyed kNN +0.07, CIs include 0), so mech's +0.25 needs its versioned
  statistics; a recency-window ridge matches mech in the most recent regime (r1: mech - it -0.08 [-0.18, +0.03]) and
  mech's whole margin is in the older regime (r0: +0.39 [+0.25, +0.53]) — [EMP-ours] CAM-REHAB-VC1, VC3 (exploratory)
- [C-RCV-4] On REHAB-A's stationary markov task the same mech planner LOSES to kNN value retrieval: -0.16 [-0.24, -0.07]
  (not run by REHAB-C because its C0 gate failed there) — [EMP-ours] CAM-REHAB-VC1 optional markov phase
- [C-RCV-5] REHAB-C's Stage F numbers re-derive exactly from the raw result files with independent code (e.g. markov
  cam_live executed vs param_init +0.42 [+0.29, +0.55], kNN - cam_live +0.21 [+0.10, +0.31]); pairs share sealed episodes
  (0 mismatches); per-seed normalisation does not inflate them (task-level +0.46, +0.18) — [EMP-ours]
  results/cam_rehab/VERIFY-C/rederive_c1.json, reviews/repro/REHAB-C-VERIFY_STAGEF.md
- [C-RCV-6] REX-CAM passes Level 6 (vs readouts reset AND vs kNN) on no task / policy on 20 fresh seeds (delayed full
  authority: +0.21 [+0.07, +0.35] vs reset but +0.11 [-0.08, +0.30] vs kNN); on REHAB-C's seeds the delayed full-
  authority case failed by 0.001 in normalised return but passed in raw return — [EMP-ours] CAM-REHAB-VC2
- [C-RCV-7] The betting gate's withheld value re-derives (+0.05 markov n.s., +0.12 [+0.02, +0.23] delayed at n = 20);
  on markov it is small largely because the gate grants full authority (identical returns in 9/20 seeds), on
  recurring / delayed alpha ends at 0 in 18-19/20 seeds — [EMP-ours] rederive_c1.json
- [C-RCV-8] The hidden regime id reaches every learner during evaluation through the public episode id
  (`eval-r0-task-i` / `eval-r1-task-i`, recurring and labworld; rehab_c/tasks.py:143), and the training regime is
  decodable from the episode counter (120/120 on recurring); the family label is constant and no payload key is
  non-public; no current arm parses ids (hash / key use only) — [EMP-ours] leak_audit.py, REHAB-C-VERIFY_LEAKS.md
- [C-RCV-9] REX-CAM (v) archive-deleted and (vi) separate-OS-process-after-load decisions (indices + U) are bitwise
  identical on 3/3 fresh-seed cells; the persisted state includes the kNN context / retrieval memories, and emptying
  them after loading changes 93-325 of 465-539 evaluation decisions — [EMP-ours] CAM-REHAB-VC2 persist
- [C-RCV-10] CAM-REHAB-C2's drift statistics re-derive exactly from the weight snapshots (sparse cam_live c +0.27, R 2.10,
  displacement ratio 0.47 [0.43, 0.51]); an exact sign-flip test rejects a symmetric random walk per seed (p 0.016-0.031)
  and the drift is not radial (weight-decay) — but analyze_c2.py's MSD exponent is time-averaged, while the registered
  single-origin exponent is 0.86 [0.70, 1.03] (includes 1); verdict unchanged — [EMP-ours] indep_c2.json
- [C-RCV-11] C0 switch counts re-read exactly; on 5 fresh families the same instrument flags 0/10 stationary streams
  (markov 0-4, delayed 0 switches) as recurring and 3/5 recurring streams; the dev-family false-recurrence result is
  family-dependent; delayed would have FAILED the registered gate on fresh families — [EMP-ours] c0_fresh.json
- [C-RCV-12] REHAB-C's operator seals the process-global Python / numpy / torch RNGs and module train/eval flags
  (detected 6/6 incl. submodule and reference-snapshot flags) but not the rehab arm's kNN context / retrieval memories
  (one fabricated entry moves the executed policy's prior by 0.50, undetected), experience-store records, archived
  record contents (digest = ids only) or model_init's mode flag — [EMP-ours] adv_operator{,2}.py, REHAB-C-VERIFY_OPERATOR.md

## kb/open_questions.md

- [Q-RCV-1] Does any learner keep mech's recurring / delayed advantage when the goal semantics (which variable,
  threshold, direction count as success) must be learned from verified outcomes instead of hand-coded? (= Q-REHABC-2's
  first half; VC1 settles its second half for delayed.)
- [Q-RCV-2] Is a minimal versioned model (two ridge versions + in-episode routing on the previous transition) enough to
  match mech on recurring, or do MechLearner's parent search / change detection matter?
- [Q-RCV-3] Why does kNN value retrieval beat the goal-parse planner on markov (-0.16) — planner horizon / soft
  heuristic, or model error on the informative task's mechanisms?
- [Q-RCV-4] What property of task families 0-2 makes MechLearner report false recurrences (11-41 switches) that
  families 40-44 do not (0-4)?

## kb/disagreements.md

- [D-RCV-1] REHAB-C: mech passes Level 6, i.e. "learned state causally improves verified returns beyond memory-only
  retrieval" (recurring, delayed) vs REHAB-C-VERIFY: on delayed the advantage is the goal parse + planner (global
  linear ridge = mech; a memory-only transition store passes the same criterion); on recurring versioned statistics
  are needed but only in combination with the goal parse; on markov the planner loses to retrieval — status: open,
  evidence CAM-REHAB-VC1 / VC3
- [D-RCV-2] REHAB-C (tasks.py docstring, test_family_label_withheld_and_regime_silent): the regime is identifiable only
  from history vs REHAB-C-VERIFY: evaluation episode ids carry the regime label; training ids encode it via the counter —
  status: open (no arm exploits it; fix proposed)
- [D-RCV-3] REHAB-C methods: the operator governs ALL learned state vs REHAB-C-VERIFY: context / retrieval memories,
  experience store and archive contents of the rehab arm are outside the seal — status: open
- [D-RCV-4] CAM-REHAB-C2 manifest: MSD exponent from |theta_{1+m} - theta_1|^2 vs analyze_c2.py: time-averaged MSD over
  origins (1.33 vs 0.86 for sparse cam_live) — status: open (verdict unaffected; deviation not recorded)
