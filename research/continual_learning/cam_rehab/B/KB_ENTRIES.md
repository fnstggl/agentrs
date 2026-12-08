# REHAB-B proposed KB lines (format kb/SCHEMA.md; the coordinator merges them)

All [EMP-ours] results are development-seed results on CPU-sized research copies (not live CAM), single team, not yet
independently rerun. Raw files and summaries: `results/cam_rehab/B/CAM-REHAB-B<n>/`; manifests:
`experiments/CAM-REHAB-B<n>/`. Intervals are 95% t across seeds.

## kb/claims.md

- [C-REHABB-1] A single transactional learning operator (snapshot -> propose with the real optimiser -> validate ->
  commit / rollback; hash-chained audit log) can govern every write path of CAM Live's schedule in the research copy
  (learner AdamW incl. decoupled weight decay, per-decision run_providers steps, consequence head-only AdamW, the
  meta-learner's functional write of policy head + trunk, EMA target, KindNormaliser running statistics, fast Bayesian
  state, anchors, warm start, restore) without changing learning: final state bitwise equal to the ungoverned schedule
  on 334 state entries, 0 bypass detections, 704 transactions per run, 3/3 seeds; cost 2.4x wall time on CPU —
  [EMP-ours] CAM-REHAB-B1 (governed), `cam_rehab/B/rehab_b/operator.py`, `tests/test_cam_rehab_b.py`
- [C-REHABB-2] With only CAM's logged learner path (frequent + per-decision steps) governed, the seal check detects
  writes from six other paths in every run: consequence refresh (110 / run: head params, its own AdamW moments, learner
  RNG), fast state (125), meta-learner policy write (27: policy head AND trunk), EMA target (27, which also copies the
  KindNormaliser buffers), anchors (4), and KindNormaliser buffer writes by validation losses computed with gradients
  (15) — [EMP-ours] CAM-REHAB-B1 (census, 3/3 seeds); paths verified at [CODE predict/consequence.py:370-445,
  reward/metalearner.py:600-645, reward/inner.py AdaptableSubset.write, predict/lc.py:319-340, predict/world.py:401-470
  @c8db8c48a]
- [C-REHABB-3] Rollback of a rejected transaction restores parameters, persistent and non-persistent buffers, optimiser
  moments AND step counts (lazily created moments are removed again), optimiser hyper-parameters, auxiliary learned
  state and sealed + unsealed RNG states bitwise: 618/618 rejections over 7 pathway types; a rejected step followed by
  more learning equals never having attempted it (test) — [EMP-ours] CAM-REHAB-B1 (stress), tests
  `test_rollback_*`. (CAM's refusal path clears the moments instead [CODE credit/checkpoint.py:1186-1206@c8db8c48a].)
- [C-REHABB-4] CAM's DecisionTrunk `center_belief` running mean is a non-persistent buffer written by every train-mode
  forward, including no-grad bootstrap passes; the operator flags it as an undeclared write after one decision and
  any state_dict checkpoint drops it — [CODE nn/decision.py:112-128@c8db8c48a] + [EMP-ours] CAM-REHAB-B1 (d)
- [C-REHABB-5] Live-like sparse regime of the research copy: 78% of learning updates are per-decision bootstrapped LCL
  steps and they carry 68% of the experiential step length; per update they improve held-out verified prediction about
  10x less than verified updates (mean d_KL -0.23e-4 [-0.38, -0.08] vs -2.31e-4 [-4.08, -0.55] nats), i.e. weakly
  beneficial, not harmful, in this copy — [EMP-ours] CAM-REHAB-B2 sparse, 5 dev seeds
- [C-REHABB-6] Gating updates by verified information (Bayesian-readout KL over frozen reference features,
  tau = 1e-3 nats) skips 73% of updates with no measurable loss of held-out verified prediction (paired final KL vs
  ungated +0.0006 [-0.0024, 0.0036]) and reduces the decline of the core's stable rank (paired +2.29 [1.17, 3.40];
  ungated 15.5 -> 11.7); scaling the AdamW step by information behaves the same (+0.0008 [-0.0029, 0.0046]) —
  [EMP-ours] CAM-REHAB-B2 sparse
- [C-REHABB-7] Budget-matched "discard small gradients" gating is worse than information gating (paired final KL
  +0.0028 [0.0006, 0.0049]) even though on the ungated trajectory the two rules would discard largely the same
  updates (Jaccard 0.65-0.97) — [EMP-ours] CAM-REHAB-B2 sparse
- [C-REHABB-8] Per-target information weighting of the loss under AdamW hurts (paired final KL +0.0137
  [0.0024, 0.0251]): AdamW is invariant to a global loss scale, so evidence has to act on the step (gate or step size),
  not on loss weights — [EMP-ours] CAM-REHAB-B2 sparse; scale invariance [EMP-src audit/CAM_LIVE_AUDIT.md §2.4]
- [C-REHABB-9] The decline of the core's stable rank in the copy follows the number of AdamW steps, not only target
  degeneracy: sparse regime ungated AdamW 15.5 -> 11.7, plain SGD and verified-only 15.5 -> 15.6 (paired +3.87
  [2.59, 5.15], +3.96 [2.47, 5.44]); dense regime (informative targets) AdamW still 15.5 -> 10.0, SGD 14.2 (paired
  +4.17 [3.79, 4.54]) — [EMP-ours] CAM-REHAB-B2 (refines the audit's [HYP] in §10: the many AdamW steps are the cause
  in the copy; whether that loses functional plasticity was not measured here)
- [C-REHABB-21] Dense-objective regime (LCL targets informative): information gating adapts by itself (skips 3% of
  updates; final KL vs ungated +0.0001 [-0.0001, 0.0002]); on the ungated trajectory a budget-matched small-gradient
  rule would discard an almost disjoint set of updates (Jaccard 0.00-0.09) that are as useful as the kept ones (mean
  d_KL of gradient-discarded updates -0.19 to -1.00 x1e-4 per seed vs -0.32 to +0.03 x1e-4 for information-
  discarded): small gradients are not uninformative per se — [EMP-ours] CAM-REHAB-B2 dense, 5 dev seeds
- [C-REHABB-10] A float64 normal-inverse-gamma sufficient-statistic head over a frozen, version-hashed snapshot of every
  module that determines phi reproduces CAM's FastBeliefState with forgetting 1.0 / no CUSUM and the joint QR posterior
  to <= 1.4e-13 (max |d mu|) over 305 lineage records; not bitwise (accumulation order changes rounding) —
  [EMP-ours] CAM-REHAB-B3 exactness + tests; [THM-src] conjugate NIG updates; `rehab_b/analytic_head.py`
- [C-REHABB-11] Across 4 warm starts in a stationary world, CAM's fast layer loses 0.39 [0.13, 0.65] MSE at every warm
  start (reset to the learned prior) while persisted heads lose exactly 0; the versioned head re-versioned at each warm
  start with exact backfill over the raw archive reaches the lowest final error (paired vs CAM's fast layer
  -0.31 [-0.56, -0.06]; vs the head frozen on the initial features -0.31 [-0.48, -0.15]); persistence alone (same
  frozen features) is worth -0.42 [-0.51, -0.34] — [EMP-ours] CAM-REHAB-B3, 5 dev seeds
- [C-REHABB-12] Accumulating forgetting-1 statistics over the drifting online features was not measurably worse than
  the versioned head in this lineage (reversion - suffstat_online -0.075 [-0.255, 0.106]); the trunk drift of the
  copy's schedule over 320 decisions is small, so the cost of the forbidden pattern was not exercised —
  [EMP-ours] CAM-REHAB-B3 (inconclusive, see Q-REHABB-1)
- [C-REHABB-13] A replica of CAM Live's per-run promotion gate (max_retention_drop 0.1, baseline = last promoted of the
  current run) reproduces all 9 published live decisions; a persistent lineage gate (historical best per capability,
  fixed 0.1 or Wilson n = 24) blocks exactly the two degraded promotions (run 20 #1: cm-planning 0.125; run 22 #1:
  mech 0.25, record-item 0.125, webfact 0.0) — [EMP-ours] CAM-REHAB-B4 replay of [EMP-ours AUDIT-1]
  audit/CAM_LIVE_AUDIT.md §9; `rehab_b/lineage.py`
- [C-REHABB-14] Synthetic warm-started lineages (lr x10 "aggressive", amendment): 24/27 promotion attempts were
  degraded in verified capability by evaluator ground truth; CAM's per-run gate promoted 14 of them, both lineage gates
  0, with 0 blocks of non-degraded attempts; destructive control: CAM admitted 11/12 post-destruction attempts, the
  noise-aware lineage gate 0/12; frozen control: 0 blocks — [EMP-ours] CAM-REHAB-B4, 3 dev seeds per condition
- [C-REHABB-15] Under the default schedule, decision agreement with a frozen reference (CAM's retention metric) fell by
  > 0.1 in 20/27 attempts while verified capability degraded in 5/27; a lineage gate that includes agreement blocks 13
  attempts with no verified degradation: agreement tracks drift of the policy head (written by the meta-learner), not
  capability — [EMP-ours] CAM-REHAB-B4 (see Q-REHABB-2)
- [C-REHABB-16] After SIGKILL, a fresh interpreter with different initial values and an empty experience store
  (retrieval impossible) reproduced every prediction bitwise and the full governed-state digest (3/3 seeds); a saved
  state with one float32 ulp flipped (checksums unchanged) is refused at load — [EMP-ours] CAM-REHAB-B5;
  `rehab_b/persistence.py` on `clr.verify.save_state`
- [C-REHABB-17] The held-out improvement of verified prediction lives in persistent parameters: initial vs restored
  world-head KL +0.0326 [0.0040, 0.0612] (n = 3), about one third each removable by resetting the world head or the
  experiential group; the analytic head beat its prior in 3/3 seeds, CAM's fast layer was worse than its prior in 1/3
  — [EMP-ours] CAM-REHAB-B5
- [C-REHABB-18] Learning continued after a full governed restart is bitwise identical to a never-restarted twin in all
  333 learned-state entries (3/3 seeds); with CAM's checkpoint semantics (refresh-optimiser moments, fast state,
  learner RNGs not carried) 209 entries differ after one more block — [EMP-ours] CAM-REHAB-B5 (amendment 1)
- [C-REHABB-19] In this environment (torch 2.14.1+cpu) every fresh interpreter starts the global torch CPU generator
  from a different seed (`torch.initial_seed()` differs between processes): learning code that draws from the global
  generator is irreproducible across restarts unless the generator state is persisted — [EMP-ours] B5 trace
  (`cam_rehab/B/PROGRESS.md`)
- [C-REHABB-20] REHAB-A's research copy writes parameters only through its learner, but writes other learned state
  outside it: the LCL betting-test state that sets decision authority (in `decide` and `verified`), the agent's
  sampling RNG, and anchors added by the agent at episode end; governed at agent-event granularity by this operator:
  0 bypass detections, behaviour bitwise equal (2/2 seeds); its first promotion of every run has no baseline, as live —
  [EMP-ours] CAM-REHAB-B6; `rehab_b/adapter_a.py`

## kb/open_questions.md

- [Q-REHABB-1] At what representation-drift magnitude does accumulating sufficient statistics over drifting features
  become measurably harmful, and is per-version backfill then necessary or is a short forgetting window enough?
  (B3 had small drift.)
- [Q-REHABB-2] Should promotion gates use verified-capability metrics (prediction of verified outcomes, routing
  correctness) as blocking metrics and decision agreement with a frozen reference only as a drift monitor? (C-REHABB-15)
- [Q-REHABB-3] Projection option for the operator: not implemented. If added, project both the raw gradient (before the
  optimiser moments) and the committed displacement, and project EMA increments too (R2-PROT note to REHAB-B).
- [Q-REHABB-4] How sensitive are the target classes and gating results to the reference feature basis of the
  information measure and to tau (only tau = 1e-3 and the initial-network basis were run)?
- [Q-REHABB-5] Do the B2 effects hold at CAM scale (d_model 768, 6 layers, F = 128) and on REHAB-A's environment?

## kb/disagreements.md

- [D-REHABB-1] REHAB-A INTERFACE v1: "there is no other write path in the research copy" vs CAM-REHAB-B6: true for
  parameters, not for learned non-parameter state (LCL authority state, anchors, agent RNG) — open, for REHAB-A
- [D-REHABB-2] Reading of the audit: near-zero-information per-decision steps are "learning on degenerate targets"
  (implicitly harmful) vs CAM-REHAB-B2: in the copy they are weakly beneficial per update but inefficient (68% of step
  length for about a quarter of the held-out improvement) and they drive the stable-rank decline — research-copy result;
  live scale untested
