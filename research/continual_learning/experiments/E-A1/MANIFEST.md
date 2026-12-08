# E-A1 — Exactness and long-horizon numerical error of incremental analytic learning (registered before running)

Registered: 2026-12-08, coordinator. Code: experiments/E-A1/run.py. Results: results/E-A1/.

Question (DIRECTIVE §6): do incremental sufficient-statistic updates reproduce joint ridge regression over all history
within a justified numerical tolerance over long horizons, and which recursion is numerically safe?

Methods compared: RidgeStats (accumulate S=Σzzᵀ, B=Σzyᵀ; Cholesky solve on demand) in float64 and float32;
RLSInverse (textbook P=A⁻¹ Woodbury recursion, chunks of 32) float64 and float32; CholeskyRLS (rank-1 factor updates)
float64 (d=64 only, cost). Reference: joint ridge by Householder QR of the augmented system [Z; √λ I] in float64
(backward stable; its own error is O(κ(Z_aug)·u), reported alongside).

Data: (a) relu random features (d ∈ {64, 256}) of the S3 compositional stream inputs; (b) synthetic Z with geometric
singular values giving κ(A) ∈ {1e2, 1e6, 1e10}. Horizon n up to 200,000 samples (checkpoints at 1e3, 1e4, 5e4, 2e5).
λ = 1e-2 and 1.

Metric: relative error ‖W_method − W_ref‖/‖W_ref‖ and max relative prediction error on 1,000 fresh test inputs.
Justified tolerance (float64, u = 1.1e-16): error ≤ 10 · κ(A) · u · log2(n) treated as "exact" (standard backward-error
bound of accumulation + Cholesky, with a factor 10 margin). Prediction: RidgeStats-f64 and CholeskyRLS-f64 meet the
tolerance at every checkpoint; RLSInverse-f32 drifts above 1e-3 for κ ≥ 1e6; RidgeStats-f32 limited to ~κ·6e-8.
Refutation: RidgeStats-f64 exceeding the tolerance at any checkpoint.

Deviation D1 (2026-12-08 ~11:20 UTC, before any result was analysed): CholeskyRLS (per-sample rank-1 update in Python,
O(d²) interpreted ops per sample) is evaluated only up to n = 10,000; beyond that it is skipped for cost. Seeds run as
separate processes. First run crashed on a float32 Cholesky failure (log_run1_crashed.txt); such failures are now
recorded as results (`<method>_failed`).
