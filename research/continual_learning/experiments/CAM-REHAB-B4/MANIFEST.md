# CAM-REHAB-B4 (REHAB-B)

| field | value |
|---|---|
| version | 1 |
| status | registered |
| registered | 2026-12-08 |
| team | REHAB-B |
| git_commit | 9fa12839137ed8ec22a786da9d23cc6ad1134708 (+ uncommitted REHAB-B files) |
| resources | CPU 103 only, 1 process, 1 BLAS / torch thread (coordinator lane, 2026-12-08 ~21:50 UTC) |
| budget | < 20 CPU-min |
| dependencies | python 3.12, torch 2.14.1+cpu, numpy 2.5.4, scipy 1.18.1 (/workspace/venvs/clr); CAM Live modules imported read-only from the research worktree cam_live/src (byte-identical to c8db8c48a: git diff c8db8c48a -- cam_live/src is empty) |

## Question

Does a persistent lineage registry of historical capability bests (heads, encoders, routing, policy) with a promotion gate catch the cross-warm-start degradation CAM Live's per-run gate promoted, without blocking non-degraded checkpoints?

## Hypothesis

[HYP] H4a: on the published live attempts the CAM replica reproduces every live decision and the lineage gate blocks run 20 #1 and run 22 #1. H4b: on synthetic lineages the CAM gate promotes checkpoints that are degraded by evaluator ground truth; the noise-aware lineage gate blocks them (destructive control: all post-destruction attempts blocked) and blocks no attempt in the frozen control.

## Refutation criterion

H4a refuted if the replica disagrees with any live decision or the lineage gate admits run 20 #1 or run 22 #1. H4b refuted if the noise-aware lineage gate blocks any frozen-control attempt, admits any destructive-control attempt after the destruction, or admits more ground-truth-degraded attempts than the CAM gate.

## Architecture

research copy of CAM Live's learning stack (cam_rehab/B/rehab_b/camsim.py): CamBaseline of audit/scripts/cam_baseline_probe.py (CAM's ExperientialCore d_model 64 / 2 layers / 4 heads / d_ff 64 / 4 slots, DecisionTrunk, FeatureMap F=32, CandidateAttention, GoalValueHead 3 members, FastPrior + FastBeliefState) + CAM's OutcomeHead world / consequence / policy heads + KindNormaliser; CAM's optimiser recipe (AdamW 1e-4 / 3e-4, wd 0.01 on >= 2-D, per-group clip 1.0, 8-step warm-up, max_share 0.9); CAM's schedule (3 per-decision LCL steps without retention; frequent update on >= 4 matured outcomes with world, lcl, fast_prior, retention providers; consequence head-only refresh with its own AdamW lr 1e-3 x 4 steps; meta-learner functional write of policy head + trunk; fast state forgetting 0.999 / CUSUM 12; anchors at family ends).

## Environment

RehabWorld (cam_rehab/B/rehab_b/camsim.py): obs 10-d context of 8 items, 5 candidate actions (6-d), goal 4-d, 4 families with family-specific mechanisms; verified binary success (logit s^T M_f a + c_f.a - 1), verified real outcome (u_f.a + 0.5 s^T R_f a + N(0, 0.3^2)), sparse objective reward (success x Bernoulli(q_obj)); outcomes mature 3 decisions later; behaviour uniform over candidates (live alpha = 0). Ground truth stays in the world object; the learner receives public records only.

## Configuration

```json
{
 "replay": "audit/CAM_LIVE_AUDIT.md \u00a79 table (9 attempts, 5 families, n = 24)",
 "seeds": [
  0,
  1,
  2
 ],
 "runs": 5,
 "block": 48,
 "conditions": [
  "cam",
  "frozen",
  "destructive"
 ],
 "tolerances": {
  "head(-KL)": 0.02,
  "routing": 0.1,
  "policy": 0.1,
  "encoder(R2)": 0.05
 },
 "cam_gate": "max_retention_drop 0.1, max_validation_drop 0.5, per-run baseline (agent.py:328-331, 1355-1366)",
 "truth_panel": "128 decisions per family"
}
```

## Commands

- train: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/exp_b4_lineage.py --seeds 0 1 2`
- evaluate / analyse: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/analyze.py B4`

## Expected outputs

results/cam_rehab/B/CAM-REHAB-B4/{replay,synthetic/<cond>/seed<k>}/{metrics,env,DONE}.json; SUMMARY.md

## Seeds

development seeds (no sealed seeds: this workstream's controlled world is not an evalx benchmark yet); per-seed values + 95% t-intervals across seeds

## Deviations from protocol

- PROTOCOL §2 process separation: except CAM-REHAB-B5, learner and world run in one process; the learner code path never receives the world object (structural separation only).
- Seeds are development seeds; no sealed evaluation seeds. Results are [EMP-ours] at development level and need an independent rerun before they count as findings.

## Amendment 1

cam / frozen / destructive seed 0 finished (cam: 0 ground-truth-degraded attempts: the default schedule learns too little in 240 decisions to interfere across families)

added condition 'aggressive' (AdamW lr 1e-3 / 3e-3, meta lr 0.05; everything else identical), seeds 0 1 2, to obtain real cross-warm-start interference in verified capabilities; same gates, same truth definition. Analysis adds a second label: degradation in CAM's own metric (policy decision agreement > 0.1 below its best so far).

[HYP] H4c: under 'aggressive', ground-truth-degraded attempts occur; the CAM gate promotes some of them (first attempt of a run has no baseline) and the noise-aware lineage gate promotes fewer. Refuted if the lineage gate admits at least as many degraded attempts as the CAM gate.
