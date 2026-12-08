# E-A1 results

Rows: 84 (manifest planned 84). Cells: max over seeds of ‖W−W_ref‖/‖W_ref‖; 'fail' = Cholesky/LinAlg failure or non-finite W.

Pre-registered refutation test (ridge_f64 above tolerance at any checkpoint): 0 violations.


| data | d | λ | κ target | n | κ(A) max | tol f64 | ridge_f64 relW (max) / fail | cholrls_f64 relW (max) / fail | rlsinv_f64 relW (max) / fail | ridge_f32 relW (max) / fail | rlsinv_f32 relW (max) / fail |
|---|---|---|---|---|---|---|---|---|---|---|---|
| feat | 64 | 0.01 | None | 1000 | 1.1e+06 | 1.2e-08 | 7.2e-14 | 3.2e-14 | 1.6e-12 | 4.3e-05 | 0.00027 |  (seeds=3)
| feat | 64 | 0.01 | None | 10000 | 6.7e+04 | 9.9e-10 | 1.5e-13 | 3.5e-14 | 2.6e-13 | 5.1e-05 | 2.9e-05 |  (seeds=3)
| feat | 64 | 0.01 | None | 50000 | 4.6e+04 | 7.9e-10 | 1.8e-13 | — | 6.9e-14 | 0.00015 | 7.5e-06 |  (seeds=3)
| feat | 64 | 0.01 | None | 200000 | 5.9e+04 | 1.1e-09 | 1e-12 | — | 1.6e-14 | 0.00038 | 2.6e-06 |  (seeds=3)
| feat | 64 | 1.0 | None | 1000 | 1.3e+04 | 1.4e-10 | 5.9e-14 | 1.6e-14 | 4.2e-15 | 2.9e-05 | 1.8e-06 |  (seeds=3)
| feat | 64 | 1.0 | None | 10000 | 4.5e+04 | 6.6e-10 | 1e-13 | 3.9e-14 | 1.8e-15 | 5.8e-05 | 6.9e-07 |  (seeds=3)
| feat | 64 | 1.0 | None | 50000 | 4.3e+04 | 7.4e-10 | 1.7e-13 | — | 1.6e-15 | 0.00013 | 7.3e-07 |  (seeds=3)
| feat | 64 | 1.0 | None | 200000 | 5.8e+04 | 1.1e-09 | 1e-12 | — | 2.6e-15 | 0.00038 | 1.7e-06 |  (seeds=3)
| feat | 256 | 0.01 | None | 1000 | 4e+05 | 4.4e-09 | 1.4e-12 | — | 1.5e-12 | 0.00066 | 0.00092 |  (seeds=3)
| feat | 256 | 0.01 | None | 10000 | 2.3e+05 | 3.3e-09 | 1.2e-12 | — | 7.2e-13 | 0.001 | 0.00019 |  (seeds=3)
| feat | 256 | 0.01 | None | 50000 | 2.1e+05 | 3.6e-09 | 3.1e-12 | — | 9.9e-14 | 0.00077 | 4.7e-05 |  (seeds=3)
| feat | 256 | 0.01 | None | 200000 | 2.1e+05 | 4.1e-09 | 3e-12 | — | 2.6e-14 | 0.0012 | 1e-05 |  (seeds=3)
| feat | 256 | 1.0 | None | 1000 | 5.1e+04 | 5.6e-10 | 2.6e-13 | — | 1.5e-14 | 0.00014 | 7.4e-06 |  (seeds=3)
| feat | 256 | 1.0 | None | 10000 | 1.6e+05 | 2.4e-09 | 1.4e-12 | — | 8e-15 | 0.0005 | 5.4e-06 |  (seeds=3)
| feat | 256 | 1.0 | None | 50000 | 1.9e+05 | 3.4e-09 | 3e-12 | — | 5.3e-15 | 0.00067 | 2.5e-06 |  (seeds=3)
| feat | 256 | 1.0 | None | 200000 | 2.1e+05 | 4e-09 | 3.7e-12 | — | 5.3e-15 | 0.0016 | 2e-06 |  (seeds=3)
| synth | 64 | 0.01 | 100.0 | 1000 | 1.1e+02 | 1.2e-12 | 5.2e-15 | 1.6e-14 | 1.9e-15 | 2.1e-06 | 1.6e-07 |  (seeds=3)
| synth | 64 | 0.01 | 100.0 | 10000 | 1e+02 | 1.5e-12 | 8.5e-15 | 5.6e-14 | 7.7e-16 | 4.9e-06 | 2.4e-07 |  (seeds=3)
| synth | 64 | 0.01 | 100.0 | 50000 | 1e+02 | 1.7e-12 | 1.7e-14 | — | 1.4e-15 | 1e-05 | 6e-07 |  (seeds=3)
| synth | 64 | 0.01 | 100.0 | 200000 | 1e+02 | 2e-12 | 4e-14 | — | 2.5e-15 | 1.8e-05 | 1.3e-06 |  (seeds=3)
| synth | 64 | 0.01 | 1000000.0 | 1000 | 9.1e+04 | 1e-09 | 3.3e-12 | 1.3e-11 | 1e-14 | 0.0015 | 3.2e-06 |  (seeds=3)
| synth | 64 | 0.01 | 1000000.0 | 10000 | 5e+05 | 7.4e-09 | 2.4e-11 | 1.1e-10 | 7.7e-15 | 0.011 | 3e-06 |  (seeds=3)
| synth | 64 | 0.01 | 1000000.0 | 50000 | 8.4e+05 | 1.4e-08 | 7.4e-11 | — | 8.4e-15 | 0.044 | 3.5e-06 |  (seeds=3)
| synth | 64 | 0.01 | 1000000.0 | 200000 | 9.6e+05 | 1.9e-08 | 1.8e-10 | — | 7e-15 | 0.078 | 3.4e-06 |  (seeds=3)
| synth | 64 | 0.01 | 10000000000.0 | 1000 | 9.9e+04 | 1.1e-09 | 5.8e-12 | 2e-11 | 1.3e-14 | 0.0034 | 2.9e-06 |  (seeds=3)
| synth | 64 | 0.01 | 10000000000.0 | 10000 | 1e+06 | 1.5e-08 | 9.9e-11 | 4.3e-10 | 1.9e-14 | 0.06 | 9.7e-06 |  (seeds=3)
| synth | 64 | 0.01 | 10000000000.0 | 50000 | 5e+06 | 8.7e-08 | 9.2e-10 | — | 7.1e-14 | 0.68 | 4.2e-05 |  (seeds=3)
| synth | 64 | 0.01 | 10000000000.0 | 200000 | 2e+07 | 3.9e-07 | 5.9e-09 | — | 2.3e-13 | all 3 fail | 0.00023 |  (seeds=3)

## Interpretation (coordinator; numbers above are the evidence)

1. **Registered prediction 1 — PASS.** RidgeStats-f64 (accumulate S,B; Cholesky solve) stays within the justified
   tolerance 10·κ(A)·u·log2(n) at every checkpoint for every configuration, up to n = 200,000 and κ(A) = 2e7
   (worst 5.9e-9 vs 3.9e-7). CholeskyRLS-f64 likewise (≤ 4.3e-10, n ≤ 1e4 per deviation D1). [EMP-ours]
2. **Registered prediction 2 — REFUTED.** RLSInverse-f32 did NOT drift above 1e-3 for κ ≥ 1e6: worst 2.3e-4 (κ=2e7,
   n=2e5); it is the most robust float32 route here. RidgeStats-f32 degrades as ≈κ·u32 and fails outright (3/3
   Cholesky failures) at κ(A)=2e7, as predicted (prediction 3 — PASS). [EMP-ours]
3. RLSInverse-f64 (block Woodbury, P symmetrised after each 32-row chunk, W updated by the innovation Y−ZW) is the most
   accurate float64 route at high κ (≤2.3e-13 vs 5.9e-9 for normal equations): the innovation form self-corrects W.
4. **Disagreement D-COORD-1** with theory/FORGETTING_THEORY.md §4.6-4.7 / check c08 ("naive P-form RLS is unusable in
   float32", measured 2.4e-2 … 23 relative error): c08's recursion is per-sample Sherman–Morrison WITHOUT re-symmetrising
   P; ours is chunked Woodbury WITH symmetrisation, λ = 1e-2 or 1. Hypothesis: loss of symmetry/positive-definiteness of
   P (and large 1/λ) drives the instability, not the inverse form per se. Planned E-A1b: same data/λ, factorial
   {per-sample, chunked} × {symmetrise, not} × λ ∈ {1e-6,1e-2,1} × float32/64.
5. Practical rule for CAM-scale analytic heads: float64 sufficient statistics + Cholesky (or float64 innovation-form
   RLS) are numerically exact over ≥2e5 updates; float32 is not exact at high κ. Memory: d² + dk float64 (d=256:
   0.5 MB; d=8192: 537 MB; d=65,536: 34 GB — see H1 for structured alternatives).
