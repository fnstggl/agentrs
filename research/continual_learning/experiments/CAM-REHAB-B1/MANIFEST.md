# CAM-REHAB-B1 (REHAB-B)

| field | value |
|---|---|
| version | 1 |
| status | registered |
| registered | 2026-12-08 |
| team | REHAB-B |
| git_commit | 9fa12839137ed8ec22a786da9d23cc6ad1134708 (+ uncommitted REHAB-B files) |
| resources | CPU 103 only, 1 process, 1 BLAS / torch thread (coordinator lane, 2026-12-08 ~21:50 UTC) |
| budget | < 10 CPU-min |
| dependencies | python 3.12, torch 2.14.1+cpu, numpy 2.5.4, scipy 1.18.1 (/workspace/venvs/clr); CAM Live modules imported read-only from the research worktree cam_live/src (byte-identical to c8db8c48a: git diff c8db8c48a -- cam_live/src is empty) |

## Question

Can one transactional operator govern EVERY parameter-writing pathway of CAM Live's learning schedule (learner AdamW incl. weight decay, per-decision steps, consequence head-only AdamW, meta-learner functional write, EMA, normalisation running statistics, fast Bayesian state, anchors, warm start, rollback) without changing the learning semantics, detect every write outside it, and roll back the full state bitwise?

## Hypothesis

[HYP] (a) with only CAM's logged learner path governed, the seal check detects writes from every other pathway (consequence refresh, meta write, EMA, fast state, anchors, validation side effects); (b) fully governed: 0 bypass detections, final state bitwise equal to the raw schedule, intact hash chain; (c) every rejected transaction restores parameters, buffers, optimiser moments / step counts, auxiliary state and RNGs bitwise; (d) the non-persistent center_belief running mean is caught as an undeclared write.

## Refutation criterion

Any rejected transaction whose post-rollback full digest differs from its pre-transaction digest; any governed run with a bypass detection or with a final state that is not bitwise equal to the raw run; any CAM write pathway that the census does not detect.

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
  2
 ],
 "families": [
  0,
  1,
  2,
  3
 ],
 "block": 32,
 "ema": true,
 "validate_every": 8,
 "stress_p_reject": 0.3
}
```

## Commands

- train: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/exp_b1_operator.py --seeds 0 1 2 --block 32`
- evaluate / analyse: `(in the same script)`

## Expected outputs

results/cam_rehab/B/CAM-REHAB-B1/{census,governed,stress,center_belief}/seed*/{metrics,env,DONE}.json

## Seeds

development seeds (no sealed seeds: this workstream's controlled world is not an evalx benchmark yet); per-seed values + 95% t-intervals across seeds

## Deviations from protocol

- PROTOCOL §2 process separation: except CAM-REHAB-B5, learner and world run in one process; the learner code path never receives the world object (structural separation only).
- Seeds are development seeds; no sealed evaluation seeds. Results are [EMP-ours] at development level and need an independent rerun before they count as findings.
