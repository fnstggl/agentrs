# ICL-IMPL report — implementing and extending the Ideal Continual Learner

Written by the coordinator from ICL-IMPL's final hand-back (the agent harness blocked report files); numbers are the
team's, per-experiment tables/raw data in results/icl/E{1,1b,2..8}.{md,json}, proofs in results/icl/DERIVATIONS.md,
manifest experiments/icl/MANIFEST.md. Status: [EMP-ours, single team] — independent rerun and adversarial review pending.

Source: Peng, Giampouras & Vidal, ICML 2023 [PR], read in full (arXiv 2305.00316v2 LaTeX + PMLR PDF). The paper has no
numerical experiments: "reproduction" = numerical tests of its propositions/constructions.

Reproduce: `PYTHONPATH=src OMP_NUM_THREADS=1 taskset -c <lane> /workspace/venvs/clr/bin/python experiments/icl/run_icl.py <E1|E1b|E2..E8> --seeds 0 1 2`
Tests: `pytest tests/test_icl_paper.py tests/test_icl_learners.py` (19). Eval seeds 0-2; thresholds tuned only on dev
seeds 100-105; 95% t-intervals.

## Code (src/clr/icl/)
paper.py — ICLRegression (Prop. 5, Eqs. 7-8, null-space form (w,K)); ICLRegressionSpan (primal form = incremental
rank-driven expansion, old coefficients frozen, width grows by rank of novel input; optional Gram re-anchoring);
ICLMatrixFactorization (§3.2.2), DualCPCA (App. G), BrandISVD (App. F Eq. 31), oja_step (Eq. 30), ogd_task (Prop. 6/
Eq. 9), EvronProjection; TolConfig (machine / drift-aware / noise-calibrated / relative thresholds).
learners.py — ICLLearner (fixed encoder + ICL layer; span/null; task or batch granularity; f32/f64), ProjectionLearner;
clr Learner protocol, fresh-process bitwise persistence tested. relaxed.py — Def. 3 relaxed learner with exact χ² slack
(§D4) + dual solver. encoders.py — ProductEncoder (context ⊗ features). streams.py — known intrinsic rank r*,
controlled conditioning, late_novelty.

## Reproduced
- E1 (continual linear regression, T=1000, n=64): under Assumption 1 the recursion returns the min-norm joint LS
  solution (= λ→0⁺ limit of cumulative ridge, §D1). float64 with drift-aware thresholds: error ≤ 5.2e-12, retention
  residual ≤ 6.5e-12, held-out prediction error ≤ 5.3e-14; error/(u·(D_T+κ_joint)) ≤ 1.7 (§D3). float32 ≤ 8e-5 unless a
  weak direction falls below threshold. Evron memoryless projection forgets (past residual 1.9-7.7×‖y‖). Prop. 6: 47/48
  OGD steps reach 1e-8 of the ICL solution (one ill-conditioned step 8e-4 after 20k it.). Prop. 4 ≤ 9.3e-17. Example 1
  reproduced (gap certificate 1.000).
- E2 (CMF + dual, T=1000, n=128), two projections + drift-aware threshold: rank exact in every run, sinθ to joint
  subspace ≤ 1.6e-14 (f64) / 3.3e-6 (f32), past reconstruction ≤ 5e-15, Remark 4 reproduced; dual CPCA exact. Oja with
  known rank forgets at intermediate checkpoints (0.89, 0.56). Brand ISVD orthogonality 4.8e-14 → 3.4e-13 over 10k
  updates, ~55 ms/update at r=64 vs ~0.5 ms ICL.
- E3 (run_stream, linear_subspaces, T=200, noise 0): all ICL variants acc 1.0, forgetting 0, = joint LS; prediction drift
  2.5e-15·std(y) f64, 8.9e-7 f32; ridge λ=1 drifts 0.026·std(y).
- E4 growth tracks intrinsic rank (T=1000): final width = r*+1 (bias) for r* ∈ {8,16,32}; ICL floats 603/1,139/2,211 vs
  ridge (S,B) 4,355 vs raw data 8.4 MB; late plasticity ratio 1.000 when task 1000 brings new directions.

## Did not reproduce / new failure modes
1. Paper-literal rank rule (usual matrix_rank threshold on "zero singular values") accepts rounding noise as constraints
   in 33-100% of 1,000-task runs (r* ∈ {16,32}): parameter error up to 0.53 vs joint, a degree of freedom lost for good;
   in-distribution R² hides it.
2. App. F "no orthogonality issue" fails: literal single-projection CMF collapses at r*=64 (rank 128, ‖KᵀK−I‖=64, 3/3
   seeds, both precisions) — kb D-ICL-1.
3. NEW: multiplicative basis drift. With novelty arriving in small energy fractions, the computed span drifts as
   θ_t ≈ (1+cκ_t)θ_{t−1} (fit log θ = −35 + 0.10 Σ log(1+κ), r = 0.85; §D3b first-order). Without re-anchoring all 12
   variant×seed runs (span-literal/span-safe/null-safe, f64) accepted spurious directions; span forms reached angle 1.0
   from the true span by t = 700-1000 (E1b). Re-anchoring on the O(d²) Gram statistic fixes f64 (0/6 spurious, error
   ≤ 2.8e-7) but not f32 (0.65-2.5; unregistered check with S in f64 still 0.18-2.6e3).
4. float32 + ill-conditioning (cond 1e3) misses weak genuine directions: retention residual up to 0.16 (E1).

## Outside the shared-model assumption
- E5 noise (T=100): hard ICL saturates after d/rank tasks; error vs W* 0.40 / 1.6 (noise 0.05 / 0.2) vs joint =
  cumulative ridge 0.0056 / 0.022 vs relaxed Def. 3 0.024 / 0.094. Hard ICL acc 0.82 / −0.19 vs ridge 0.997 / 0.953.
  Relaxed keeps its per-task guarantee (max (L_i−c_i)/ε_i = 0.98) at 3.8 MB vs ridge 35.9 KB.
- E6 conflicts (mechanism_regression): hard ICL never forgets because it never learns (learning acc −0.46, stuck on
  mechanism 1; gap certificate fires on 88% of tasks from task 2). Relaxed needs slack ×1024 then forgets up to 1.87 R²;
  ridge compromises at 0.16. A context⊗feature product encoder restores compatibility: ICL 0.996, forgetting 0.
- E7 capacity (random facts): ICL keeps the first ~d facts exactly then has zero plasticity; ridge retains no task above
  R² 0.99 but averages ≈ 0.
- E8 unseen combinations (fixed encoder + ICL layer): hard ICL R² −1 trained and unseen (min-norm interpolation of the
  encoder's approximation error; statistical, not numerical); energy-threshold ICL (§D5) 0.73 / 0.71 vs ridge
  0.858 / 0.843; product encoder beats generic relu-512 on unseen combinations (0.843 vs 0.729, both ridge).

## ICL vs cumulative ridge
Compatible noise-free streams: ICL exact, = λ→0 limit of ridge; ridge with λ>0 forgets O(λ/s²) (§D7); ICL's dual form
stores less (2,080 B vs 35.9 KB at saturation, E3). With noise, approximation error or conflict, ridge (the aggregate
relaxation) was better in every experiment; hard ICL is lexicographic and unstable; Def. 3 gives per-task guarantees at
linear-in-T storage.

## Limitations
Exactness is w.r.t. training constraints (test retention exact only for test inputs in the training span); long-horizon
exactness with incremental novelty needs O(d²) float64 state (Q-ICL-1/2); drift constants empirical (§D3 first-order);
wall times inflated by the loaded machine; two concentration lemmas used without fetched sources.
