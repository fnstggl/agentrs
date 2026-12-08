# CAM-REHAB-B3 (REHAB-B)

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

Does a float64 sufficient-statistic head over a frozen, version-hashed feature snapshot (forgetting 1.0) keep and accumulate verified knowledge across warm starts where CAM's FastBeliefState (forgetting 0.999, reset at warm start, drifting features) loses it, and does accumulating statistics over drifting online features cost accuracy?

## Hypothesis

[HYP] H3a: cam_fast returns to prior-level error after every warm start, analytic_v0 does not (after-warm-start MSE equals end-of-previous-run MSE bitwise, frozen features). H3b: analytic_v0's posterior equals the joint QR posterior on all lineage data to <= 1e-10. H3c: suffstat_online (accumulating across drifting bases) is not better than analytic_reversion at lineage end. H3d: analytic_reversion (re-versioned with exact backfill) is at least as accurate as analytic_v0 at lineage end.

## Refutation criterion

H3a refuted if analytic_v0's after-warm-start MSE differs from the previous end-of-run MSE, or cam_fast's after-warm-start MSE is not higher than its previous end-of-run MSE on >= 3 of 5 seeds. H3b refuted if max |mu - mu_joint| > 1e-10 on any seed. H3c/H3d refuted by a paired 95% CI across seeds excluding 0 in the opposite direction.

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
 "runs": 5,
 "block": 64,
 "families": "uniform per episode (stationary)",
 "panel_per_family": 24,
 "heads": [
  "cam_fast",
  "cam_fast_persist",
  "suffstat_online",
  "analytic_v0_reset",
  "analytic_v0",
  "analytic_reversion"
 ]
}
```

## Commands

- train: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/exp_b3_analytic.py --seeds 0 1 2 3 4 --runs 5 --block 64`
- evaluate / analyse: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/analyze.py B3`

## Expected outputs

results/cam_rehab/B/CAM-REHAB-B3/seed<k>/{metrics,env,DONE}.json; SUMMARY.md

## Seeds

development seeds (no sealed seeds: this workstream's controlled world is not an evalx benchmark yet); per-seed values + 95% t-intervals across seeds

## Deviations from protocol

- PROTOCOL §2 process separation: except CAM-REHAB-B5, learner and world run in one process; the learner code path never receives the world object (structural separation only).
- Seeds are development seeds; no sealed evaluation seeds. Results are [EMP-ours] at development level and need an independent rerun before they count as findings.
