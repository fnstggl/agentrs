# RES-G-SOLVERS (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `6c956cc09a2818d57dcac525f670850b6809657f5c48ee1c788a194658c848b1`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** DIRECTIVE Part 5 §14 solver list: for cumulative ridge / linear-Gaussian evidence, which solvers are exact, exact-to-tolerance or approximate, and what are their measured errors vs a long-double-refined float64 reference, their cost and their persistent memory, on E-B1 dev episodes (known intrinsic rank, late low-energy directions), on E-A1-like conditioning (kappa 1e2/1e6/1e10, n = 20,000) and on sparse (k-of-D WTA) and routed (block-diagonal) feature maps?

**Hypothesis.** [HYP] S1: direct and recursive exact solvers (Cholesky on statistics, incremental QR, Potter square-root RLS, innovation-form Woodbury with re-symmetrisation) stay within 1e-8 relative W error of the reference in float64 on every condition with lambda >= 1e-2; incremental QR and Potter are the most accurate at lambda = 1e-6. S2: block Woodbury in W = P B form (non-innovation) is the least accurate float64 exact recursion (error grows with kappa). S3: PCG at rtol 1e-10 either meets a W error <= kappa * 1e-10 or RAISES SolverNotConverged (never silent). S4: block-diagonal is exact (error <= 1e-10) on the routed feature map and approximate with a reported omitted cross-covariance on every dense condition; truncated / Nystrom / Frequent-Directions at 1/4 memory are approximate with errors >= 1e-3 on E-B1 and destroy the late low-energy directions.

**Refutation criterion.** S1 refuted if any listed exact solver exceeds 1e-8 relative W error at lambda >= 1e-2. S3 refuted if PCG returns (no exception) with a true relative residual > rtol. S4 refuted if block-diagonal exceeds 1e-10 on the routed map or reports zero omitted covariance on a dense condition.

**Git commit at registration.** `ca9802fdc3e60d8c4156d74854ffc7874d2d31fe`

**Architecture configuration.**
```json
{
 "float32": "not repeated here: experiments/E-A1b covers float32 inverse forms",
 "reference": "QR of the augmented system + 4 rounds of iterative refinement with long-double residuals (clr.components.solvers.reference_ridge)",
 "solvers": "clr.components.solvers (cholesky, incremental_qr, sqrt_rls_potter, woodbury x {innovation, P B} x {per-sample SM, block} x {sym, nosym}, sparse_direct (SuperLU), pcg rtol 1e-10, block_diagonal block 16, truncated_eig rank d/4, nystrom m d/4, frequent_directions ell d/4)"
}
```

**Environment configuration.**
```json
{
 "conditions": [
  "E-B1 calib, dev seeds 0,1, lambda 1e-6 / 1e-2",
  "E-B1 'full' preset (d 256, 200 tasks, low energy 1e-8), dev seed 0, lambda 1e-6 / 1e-2",
  "synthetic E-A1 generator d 64, kappa 1e2/1e6/1e10, n 20,000, chunk 32, seeds 0,1, lambda 1e-2 / 1",
  "k-of-D WTA features (D 512, k 16) and routed features (8 cells x 16) of E-B1 calib inputs, lambda 1e-2"
 ]
}
```

**Seeds.**
```json
{
 "dev": [
  0,
  1
 ],
 "sealed": 0
}
```

**Resource budget.**
```json
{
 "cpus": "48 only",
 "memory_gb": 1,
 "threads": 1,
 "wall_estimate_min": 10
}
```

**Dependencies.**
```json
{
 "numpy": "2.5.4",
 "python": "3.12.16",
 "scipy": "1.18.1"
}
```

**Training command.** `cd research/continual_learning && PYTHONPATH=src taskset -c 48 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-G-SOLVERS/run.py`

**Evaluation command.** `cd research/continual_learning && PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-G-SOLVERS/analyze.py`

**Expected outputs.**
- results/RES-G/solvers/rows.jsonl
- results/RES-G/solvers/env.json
- results/RES-G/solvers/SUMMARY.md
- results/RES-G/solvers/DONE.json

**Status at registration.** registered

**Deviations.** none at registration
