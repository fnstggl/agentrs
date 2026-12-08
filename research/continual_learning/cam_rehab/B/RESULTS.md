# REHAB-B results (CAM Live learning rehabilitation: DIRECTIVE Part 6 items 1, 2, 3, 4, 8; Part 5 §30 B, D, E)

Scope of every [EMP-ours] statement below: CPU-sized research copies (CAM Live's own modules at c8db8c48a, d_model 64,
2 core layers, F = 32), controlled vector worlds, development seeds, one team, no independent rerun yet. Nothing was
deployed; live CAM was never imported, run or signalled. Generated summaries (per seed + 95% t-intervals) are in
`results/cam_rehab/B/CAM-REHAB-B<n>/SUMMARY.md` (from raw files by `cam_rehab/B/scripts/analyze.py`); manifests and
amendments in `experiments/CAM-REHAB-B<n>/`. Tests: `tests/test_cam_rehab_b.py` (23 pass).

## 1. Unified learning operator (item 3, Stage D) — CAM-REHAB-B1, B6

Built (`rehab_b/operator.py`): every learned-state entry (parameters, all buffers incl. non-persistent, optimiser
moments + step counts + hyper-parameters, auxiliary state, RNGs) is registered; each write path is a declared pathway
with a write set; `apply` = verify seal -> snapshot -> pre-validators -> real proposal -> diff -> write-set / protected
/ finiteness / pathway validators -> commit (re-seal, hash-chained audit entry) or bitwise rollback.

- Governed CAM schedule == ungoverned schedule bitwise (334 entries, 3/3 seeds), 0 bypasses, 704 transactions per run,
  2.4x wall time [EMP-ours B1].
- Census of the CAM schedule with only the learner's logged path governed: six other write paths detected in every run
  (consequence refresh with its own AdamW, fast state, meta-learner write of policy head + trunk, EMA target, anchors,
  KindNormaliser writes from validation losses computed with gradients) [EMP-ours B1; CODE pointers in KB C-REHABB-2].
- 618/618 rejected transactions restored the full state bitwise, incl. optimiser moments and step counts and all RNGs
  [EMP-ours B1]; tests prove that a direct parameter write, an optimiser step outside the operator, a moment tamper, a
  buffer side effect and RNG consumption are each detected, and that a rejected step followed by learning equals never
  attempting it.
- REHAB-A's copy: parameters are written only through its learner, but the LCL betting-test state (decision
  authority), the agent RNG and anchors are written by the agent outside the learner; governed at event granularity with
  0 bypasses and identical behaviour [EMP-ours B6].
- Not done: no gradient / displacement projection mode (protection here is write sets + validators + rollback).

## 2. Evidence-aware updates (item 2, Stage D) — CAM-REHAB-B2

Information of a target = KL belief change of a Bayesian logistic readout over FROZEN reference features at the
learner's current prediction of the target's verified component (closed form in `rehab_b/evidence.py`; equals CAM's
Gaussian-update KL with pseudo-noise 1/h). Classes: verified (>= tau = 1e-3 nats), bootstrapped (below tau and mostly
the learner's own bootstrap), near-zero (below tau otherwise).

Sparse (live-like) regime, 5 seeds [EMP-ours B2]:
- 78% of updates are bootstrapped LCL steps carrying 68% of the experiential step length; per update they help
  held-out verified prediction ~10x less than verified updates (-0.23e-4 vs -2.31e-4 nats), but do not hurt.
- gate_info: skips 73% of updates, final KL unchanged (paired +0.0006 [-0.0024, 0.0036]), less stable-rank decline
  (+2.29 [1.17, 3.40]); scale_lr_info equivalent (+0.0008 [-0.0029, 0.0046]).
- gate_gradnorm (same skip budget) is worse than gate_info: +0.0028 [0.0006, 0.0049].
- weight_targets (per-target loss weights under AdamW) is worse than ungated: +0.0137 [0.0024, 0.0251].
- sgd +0.0133 [-0.0129, 0.0395] (n.s.); verified_only +0.0037 [-0.0006, 0.0080] (n.s.).
- The core's stable-rank decline (15.5 -> 11.7) follows the number of AdamW steps: SGD and verified-only keep it
  flat (15.5 -> 15.6); in the dense regime AdamW still declines (15.5 -> 10.0) with informative targets.

Dense-objective regime (LCL targets informative), 5 seeds [EMP-ours B2]: gate_info skips only 3% (final KL +0.0001
[-0.0001, 0.0002]); scale_lr_info +0.0033 [-0.0012, 0.0077]; sgd +0.0141 [-0.0014, 0.0297]. On the ungated trajectory
a budget-matched gradient rule would discard an almost disjoint set of updates (Jaccard <= 0.09) that are as useful as
the kept ones: small gradients are not uninformative per se, whereas information gating discards only what carries no
verified information in either regime.

## 3. Persistent analytic learning across warm starts (item 1, Stage B) — CAM-REHAB-B3

`FeatureSnapshot` freezes and hashes every module that determines phi; `VersionedAnalyticHead` keeps float64 NIG
sufficient statistics per feature version (forgetting 1.0, refuses other versions, re-versioning = new block with exact
backfill, never merged), materialised posterior, fail-closed load.
- Equals CAM's FastBeliefState(forgetting 1) and the joint QR posterior to <= 1.4e-13 (305 records) [EMP-ours B3].
- CAM's fast layer loses 0.39 [0.13, 0.65] MSE at every warm start; persisted heads lose 0 [EMP-ours B3].
- Re-versioning with backfill is best at lineage end (vs CAM fast layer -0.31 [-0.56, -0.06]; vs frozen initial
  features -0.31 [-0.48, -0.15]); persistence alone is worth -0.42 [-0.51, -0.34] [EMP-ours B3].
- Accumulating across drifting online features was not measurably worse here (-0.075 [-0.255, 0.106]): drift was
  small; inconclusive (Q-REHABB-1).

## 4. Lineage retention baselines (item 4, Stage E) — CAM-REHAB-B4

- Replay of the 9 published live attempts: the per-run gate replica reproduces 9/9 live decisions; the lineage gate
  blocks run 20 #1 and run 22 #1 (old-family agreement 1.0 -> 0.125 / 0.25, 0.125, 0.0), which live CAM promoted
  [EMP-ours B4 on AUDIT-1's table].
- Synthetic lineages: aggressive learning, 24/27 attempts degraded (ground truth): CAM promoted 14, lineage gates 0,
  0 false blocks; destructive control: CAM 11/12 admitted after destruction, lineage 0/12; frozen control 0 blocks.
- Default schedule: agreement with a frozen reference dropped > 0.1 in 20/27 attempts but verified capability in 5/27;
  blocking on agreement gives 13 blocks without verified degradation (Q-REHABB-2).

## 5. Fresh-process persistence (item 8) — CAM-REHAB-B5

Train -> save (checksummed full governed state) -> SIGKILL -> fresh interpreter with other initial values and an empty
experience store -> audited restore -> evaluate [EMP-ours B5, 3 seeds]:
- all predictions and the full state digest bitwise equal; one-ulp corruption refused;
- world-head held-out KL improvement over the initial parameters persists (+0.0326 [0.0040, 0.0612] when reverted);
  analytic head better than its prior in 3/3 seeds; CAM's fast layer worse than its prior in 1/3;
- continuing after the restart == never-restarted twin in all 333 learned-state entries; CAM checkpoint semantics
  change 209 entries; the global torch generator is seeded randomly per interpreter here (C-REHABB-19).

## What could not be done

- Reading the live promotion logs was refused by the permission system; the replay uses AUDIT-1's published table.
- No sealed seeds / evalx process separation except B5 (deviation recorded in every manifest).
- No projection option; no tau / reference-basis sensitivity for the information measure; no CAM-scale run.
