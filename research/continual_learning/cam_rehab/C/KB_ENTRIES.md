# REHAB-C proposed KB entries (for kb/claims.md, kb/open_questions.md, kb/disagreements.md; coordinator merges)

Format: kb/SCHEMA.md. Scope of every [EMP-ours]: CPU-sized research copies (REHAB-A's 316 k-parameter CAM copy, CAM
modules verbatim from c8db8c48a), controlled tasks and CAM's LabWorld (byte-identical copy), family label withheld from
every learner, evaluator streams formula-derived (not clr.evalx.sealed salts), learner in a separate spawned process,
single team, not independently rerun. Numbers: paired mean [95 % t-interval] over seeds, Δ normalised return with
Δ raw discounted return; generated tables in results/cam_rehab/C/REPORT.md (the final numbers there supersede the
interim values copied here; n is stated with every number). Nothing deployed; live CAM never imported, run or signalled.

## kb/claims.md

- [C-REHABC-1] SYN-MECH's Stage C0 gate, operationalised label-free with RES-E's MechLearner on the public transition
  stream (registered rule: sparse in-degree AND >= 1 version re-activation with >= 2 confirmed versions, in >= 2 of 3
  dev seeds), PASSES on recurring, delayed, silent_rare, labworld and fails on markov — but delayed and silent_rare have
  stationary mechanisms and markov shows 0-27 version switches per 120-episode stream: the statistic is not specific to
  recurring mechanisms (false recurrences) — [EMP-ours] experiments/CAM-REHAB-C0, results/cam_rehab/C/CAM-REHAB-C0/summary.json
- [C-REHABC-2] REHAB-B's operator, extended to the process-global python / numpy RNGs and module train/eval flags
  (REHAB-VERIFY B1's two undetected bypasses) and to the state REHAB-C adds (analytic head, evidence trackers, lineage
  registry and its promoted state, raw archive), governs every learning event of the rehabilitated CAM copy as one
  hash-chained transaction with an empty-write-set evaluation block; governed and ungoverned runs are bitwise identical
  (evaluation results and final weight digests, markov seeds 0-4, 5/5) — [EMP-ours] CAM-REHAB-C1 (rehab vs rehab_ungov),
  tests/test_cam_rehab_c.py (12 pass)
- [C-REHABC-3] REHAB-A's A2 `cam_live` arm reruns bitwise from REHAB-A's code and exact evaluator (held-out success at
  every checkpoint, ordinary and learned policy, seeds 0-4) — determinism of the builder code, not an independent
  replication of the science — [EMP-ours] CAM-REHAB-C1 cam_live_a2rep
- [C-REHABC-4] REX-CAM (SYN-SIMPLE §7, research scale, under CAM's betting authority) is NOT refuted by its registered
  criteria on markov / recurring / delayed at n = 20: existing CAM never beats it by >= 0.05 held-out success
  (ii)-(iii) = -0.01 / 0.00 / -0.01, and (iii)-(iv) pooled = +0.050 [0.025, 0.075] (ordinary policy); but (iii)-(iv) is
  ~0 on recurring and delayed (the betting test grants REX no authority there), and REX-CAM is significantly worse than
  kNN retrieval on markov (-0.19 [-0.33, -0.05] normalised, raw -0.044 [-0.071, -0.018]); (v) archive deletion and (vi)
  fresh-process restart leave every decision bitwise unchanged — [EMP-ours] CAM-REHAB-C1 (interim, n = 19-20)
- [C-REHABC-5] kNN retrieval over the agent's own verified decisions beats existing CAM's executed policy on markov
  (+0.21 [0.10, 0.31] normalised; raw +0.052 [0.027, 0.077]) and recurring (+0.12 [0.01, 0.23]) and beats CAM's
  full-authority learned policy on markov (raw +0.044 [0.018, 0.069]), n = 20, families 0-19 (agrees with
  REHAB-VERIFY's A2 rerun on fresh families) — [EMP-ours] CAM-REHAB-C1 (interim)
- [C-REHABC-6] On the history-dependent tasks (recurring, delayed) existing CAM's learned parameters do not change its
  executed policy (Δ vs parametric knowledge at the initial state +0.00 [-0.00, 0.01] / +0.04 [-0.04, 0.12]); its
  full-authority policy gains at most +0.11 / +0.17 (CIs touching 0) and does not beat kNN — the ExperientialCore's
  history integration does not translate into decision gains on tasks that need history — [EMP-ours] CAM-REHAB-C1 (interim)
- [C-REHABC-7] The mechanism-library arm `mech` (RES-E MechLearner NIG statistics + particle-rollout planner over the
  proposals, parsing the public typed goal; fixed authority 4) is the only arm passing Level 6 at research scale
  (vs its initial state AND vs kNN, paired CIs > 0) on recurring (+0.34 / +0.18) and delayed (+0.41 / +0.31), and
  meets SYN-MECH's registered "mech >= cam_live + 0.25" there (+0.31 [0.19, 0.43] / +0.39 [0.30, 0.49]); under CAM's
  betting authority (`mech_gated`) the executed gain shrinks to +0.24 (recurring) and 0.00 (delayed: authority never
  granted). Not neural parameters; not VMWM itself — [EMP-ours] CAM-REHAB-C1 (interim, n = 19-20)
- [C-REHABC-8] Across 8 warm-started runs in the live-like sparse regime, existing CAM's parameter drift is directed,
  not a random walk: successive-increment cosine 0.27 [0.24, 0.30], diffusion ratio 2.10 [2.01, 2.18], MSD exponent
  1.33 [1.29, 1.38] (n = 5) with zero capability change; the rehabilitated variant halves the across-warm-start
  displacement (0.47 [0.43, 0.51] of CAM's; registered 'stops it' threshold 0.5 not met) but its remaining drift is
  more directed (cosine 0.48) — [EMP-ours] CAM-REHAB-C2 (interim, seeds 0-4)

## kb/open_questions.md

- [Q-REHABC-1] Is the C0 gate's false-recurrence rate a property of MechLearner's detector under misspecification
  (threshold / gated mechanisms, clipping, hidden lagged actions) or of the statistic itself? A count/binary likelihood
  or variance floor (ADV-CAM item 5) and a stationary-null calibration per task should be tried before using C0 as a gate.
- [Q-REHABC-2] mech's advantage combines (a) a world model with versioned mechanisms, (b) a planner that reads the
  typed goal, (c) fixed authority. Which part carries it? A `mech` arm with the goal learned from verified outcomes only,
  and REX-CAM / CAM with the same planner on their own predictions, would separate them.
- [Q-REHABC-3] Why does the betting test grant authority to no learned arm on delayed and almost none on recurring
  although the full-authority policies of mech / REX gain there? (bet_increment uses the immediate verified reward of the
  executed decision; with delayed effects the immediate reward of decision t is caused by decision t-1.)

## kb/disagreements.md

- [D-REHABC-1] REHAB-A A2 / RESULTS §2: "parametric equals kNN retrieval" vs CAM-REHAB-C1 (20 families incl. 15 new):
  kNN retrieval is better than existing CAM's executed and full-authority policies on markov — agrees with
  REHAB-VERIFY's fresh-family rerun; settled against A2's statement.
- [D-REHABC-2] SYN-MECH §7: "C0 measures whether CAM's typed fields show recurring mechanism versions" vs
  CAM-REHAB-C0: the label-free statistic fires on stationary worlds; as operationalised it does not discriminate — open.
