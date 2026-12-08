# CAM-REHAB-B5 (REHAB-B)

| field | value |
|---|---|
| version | 1 |
| status | registered |
| registered | 2026-12-08 |
| team | REHAB-B |
| git_commit | 9fa12839137ed8ec22a786da9d23cc6ad1134708 (+ uncommitted REHAB-B files) |
| resources | CPU 103 only, 1 process, 1 BLAS / torch thread (coordinator lane, 2026-12-08 ~21:50 UTC) |
| budget | < 15 CPU-min |
| dependencies | python 3.12, torch 2.14.1+cpu, numpy 2.5.4, scipy 1.18.1 (/workspace/venvs/clr); CAM Live modules imported read-only from the research worktree cam_live/src (byte-identical to c8db8c48a: git diff c8db8c48a -- cam_live/src is empty) |

## Question

Which experience-derived improvements survive a kill and a fresh process with retrieval disabled, i.e. live in persistent learned state, and is the restored state bitwise identical?

## Hypothesis

[HYP] H5a: every prediction of the fresh process equals process 1's bitwise and the full governed state digest matches. H5b: the held-out improvement of the world head over its initial parameters persists; the analytic head's improvement persists; CAM's warm-start semantics (fast state reset) discards the fast layer's improvement.

## Refutation criterion

H5a refuted by any non-bitwise prediction or digest mismatch on any seed. H5b: reported per seed with the ablation table; refuted for a component if its ablation does not change held-out error in the expected direction on >= 2 of 3 seeds.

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
 "block": 48,
 "kill": "SIGKILL after save",
 "eval_process": "fresh interpreter, different initial values, empty experience store"
}
```

## Commands

- train: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/exp_b5_fresh.py --seeds 0 1 2`
- evaluate / analyse: `(fresh process spawned by the same script)`

## Expected outputs

results/cam_rehab/B/CAM-REHAB-B5/seed<k>/{state.npz(+.sha256),pred_process1.npz,train.json,eval.json,metrics.json,DONE.json}

## Seeds

development seeds (no sealed seeds: this workstream's controlled world is not an evalx benchmark yet); per-seed values + 95% t-intervals across seeds

## Deviations from protocol

- PROTOCOL §2 process separation: except CAM-REHAB-B5, learner and world run in one process; the learner code path never receives the world object (structural separation only).
- Seeds are development seeds; no sealed evaluation seeds. Results are [EMP-ours] at development level and need an independent rerun before they count as findings.

## Amendment 1 (registered before any B5 run)

Added (i) E-B11-style negative control: one array of the saved state perturbed by one float32 ulp with the checksums left unchanged must be refused at load; (ii) continuation after the restart vs a never-restarted twin (same seed, same event stream): 'restart' = fresh process + full governed restore + the environment/episodic side (store, pending outcomes, world RNG) restored from sim_state.pkl, then one more block on family 0; 'cam' = the same but with CAM checkpoint semantics (consequence-refresh optimiser, fast state, learner RNGs and non-persistent buffers NOT carried); 'twin' = no restart.

[HYP] H5c: 'restart' continuation is bitwise identical to the twin (full-state digest); 'cam' is not. Refuted by any digest difference for 'restart' on any seed.
