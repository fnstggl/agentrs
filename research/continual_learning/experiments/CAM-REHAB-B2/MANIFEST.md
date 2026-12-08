# CAM-REHAB-B2 (REHAB-B)

| field | value |
|---|---|
| version | 1 |
| status | registered |
| registered | 2026-12-08 |
| team | REHAB-B |
| git_commit | 9fa12839137ed8ec22a786da9d23cc6ad1134708 (+ uncommitted REHAB-B files) |
| resources | CPU 103 only, 1 process, 1 BLAS / torch thread (coordinator lane, 2026-12-08 ~21:50 UTC) |
| budget | < 2 CPU-h |
| dependencies | python 3.12, torch 2.14.1+cpu, numpy 2.5.4, scipy 1.18.1 (/workspace/venvs/clr); CAM Live modules imported read-only from the research worktree cam_live/src (byte-identical to c8db8c48a: git diff c8db8c48a -- cam_live/src is empty) |

## Question

Which training targets of CAM's schedule carry verified information, and does each update improve held-out verified predictions? Do gating, weighting or step-size strategies based on a defined information measure beat CAM's ungated AdamW, and is discarding small-gradient updates a sound proxy?

## Hypothesis

[HYP] H2a: in the live-like sparse regime most per-decision LCL updates are bootstrapped or near-zero-information yet carry a large share of the experiential step length (AdamW scale invariance), and their mean held-out effect is not better than verified updates. H2b: evidence-aware strategies (gate_info, scale_lr_info) reach a held-out KL no worse than cam. H2c: budget-matched small-gradient gating discards a different set of updates than information gating and is not better than it. H2d: in the dense-objective regime gating bootstrapped steps is not beneficial (small gradients are not uninformative per se).

## Refutation criterion

H2a refuted if bootstrapped + near-zero updates take < 30% of experiential step length in the sparse regime, or their per-update mean d_kl is more negative (better) than verified updates' with a 95% CI excluding 0 across seeds. H2b refuted for a strategy if its final KL exceeds cam's with a paired 95% CI (5 seeds) excluding 0. H2c refuted if gate_gradnorm's final KL is lower than gate_info's with a paired 95% CI excluding 0. H2d refuted if gate_info beats cam in the dense regime with a paired 95% CI excluding 0.

## Architecture

research copy of CAM Live's learning stack (cam_rehab/B/rehab_b/camsim.py): CamBaseline of audit/scripts/cam_baseline_probe.py (CAM's ExperientialCore d_model 64 / 2 layers / 4 heads / d_ff 64 / 4 slots, DecisionTrunk, FeatureMap F=32, CandidateAttention, GoalValueHead 3 members, FastPrior + FastBeliefState) + CAM's OutcomeHead world / consequence / policy heads + KindNormaliser; CAM's optimiser recipe (AdamW 1e-4 / 3e-4, wd 0.01 on >= 2-D, per-group clip 1.0, 8-step warm-up, max_share 0.9); CAM's schedule (3 per-decision LCL steps without retention; frequent update on >= 4 matured outcomes with world, lcl, fast_prior, retention providers; consequence head-only refresh with its own AdamW lr 1e-3 x 4 steps; meta-learner functional write of policy head + trunk; fast state forgetting 0.999 / CUSUM 12; anchors at family ends).

## Environment

RehabWorld (cam_rehab/B/rehab_b/camsim.py): obs 10-d context of 8 items, 5 candidate actions (6-d), goal 4-d, 4 families with family-specific mechanisms; verified binary success (logit s^T M_f a + c_f.a - 1), verified real outcome (u_f.a + 0.5 s^T R_f a + N(0, 0.3^2)), sparse objective reward (success x Bernoulli(q_obj)); outcomes mature 3 decisions later; behaviour uniform over candidates (live alpha = 0). Ground truth stays in the world object; the learner receives public records only.

## Configuration

```json
{
 "seeds": [
  0,
  1,
  2,
  3,
  4
 ],
 "regimes": {
  "sparse": 0.02,
  "dense": 0.3
 },
 "strategies_sparse": [
  "cam",
  "gate_info",
  "gate_gradnorm",
  "scale_lr_info",
  "weight_targets",
  "sgd",
  "verified_only"
 ],
 "strategies_dense": [
  "cam",
  "gate_info",
  "scale_lr_info",
  "sgd"
 ],
 "tau_nats": 0.001,
 "families": [
  0,
  1,
  2,
  3
 ],
 "block": 64,
 "panel_per_family": 12,
 "information_reference_features": "frozen FeatureSnapshot of the initial network (version-hashed)",
 "sgd_lr": "pre-registered pilot on seed 99 (sparse, 2 families x 48 decisions) over {0.01, 0.03, 0.1, 0.3}, lowest final KL",
 "gate_gradnorm_threshold": "running quantile of the update gradient norms equal to gate_info's skip fraction on the same seed (budget-matched)"
}
```

## Commands

- train: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/exp_b2_evidence.py --regime sparse; OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/exp_b2_evidence.py --regime dense --strategies cam gate_info scale_lr_info sgd`
- evaluate / analyse: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/analyze.py B2`

## Expected outputs

results/cam_rehab/B/CAM-REHAB-B2/<regime>/<strategy>/seed<k>/{updates.jsonl,metrics.json,env.json,DONE.json}; SUMMARY.md

## Seeds

development seeds (no sealed seeds: this workstream's controlled world is not an evalx benchmark yet); per-seed values + 95% t-intervals across seeds

## Deviations from protocol

- PROTOCOL §2 process separation: except CAM-REHAB-B5, learner and world run in one process; the learner code path never receives the world object (structural separation only).
- Seeds are development seeds; no sealed evaluation seeds. Results are [EMP-ours] at development level and need an independent rerun before they count as findings.
