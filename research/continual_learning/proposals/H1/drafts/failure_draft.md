## 5. Failure analysis (what breaks, when, and how it shows)

| # | failure | condition | symptom | status |
|---|---|---|---|---|
| F1 | storage wall | dense features, N >> D^2 | exact state Theta(D^2): 34 GB at D = 65,536 (no exact alternative, T2) | proven + measured (E1) |
| F2 | capacity is D, not combinatorial | any fixed-feature linear readout | eps-retention phase transition at N = D (all facts degrade together, e.g. 26% within 1e-2 at 1.1 D) | proven + measured (T3, E2) |
| F3 | saturation interference | N >= numerical rank of features | one new fact moves every stored fact by ~1e-2 rms (vs 1e-9 below capacity) | proven + measured (T4, E3) |
| F4 | Hebbian / diagonal statistics | any load N >= D/k | retrieval error ~ Var(y) or worse (no error correction) | measured (E2-approx) |
| F5 | low-rank sketches | memorisation (flat spectrum) | eps-capacity = ell, error bound grows with N | proven + measured (T5, E2-approx) |
| F6 | unstructured sparsity | random k-of-D supports | exact sparse statistic grows with N (WTA: 3.5% of D^2 at N = 10^5, D = 16k, k = 16; sub-uniform but unbounded so far); certified CG slow at small lam | T2d upper bound + measured (E8) |
| F7 | routing inefficiency | routed blocks, random loads | eps-capacity 0.73 D (b = 64) / 0.86 D (b = 256) instead of D | proven + measured (T3c, E2) |
| F9 | router must be fixed | any learned / re-fitted router | changing r(x) changes the feature map: stored statistics no longer correspond to the history (exactness lost without raw data) | by construction |
| F10 | bitwise determinism is path-dependent | any learner, any BLAS | same input in a batch vs alone differs by up to 2e-14 (6e-7 for fp32 MLP); caches rebuilt with a different GEMM blocking differ in the last bits | measured (E6); fixed for the dual by replaying the original blocking |
| F11 | joint-equivalence is not retention | contradictory or over-capacity streams | old-task scores move with the joint optimum (forgetting_max > 0 in E2/E4/E5) | by T1 |
| F12 | only quadratic objectives are exactly accumulable | classification by one-hot least squares | no calibrated probabilities; class-imbalance handled only through targets | scope limit |
| F13 | large dense statistics crash the BLAS | one float64 matrix >= 2^31 bytes (D = 16,384) on this numpy 2.5.4 / scipy-openblas 0.3.34 build | segfault inside `Z.T @ Z` (K = 1,024) and inside LAPACK `potrf`; D = 12,288 (1.2 GB) runs | measured (E1); worked around by 4,096-blocked accumulation, Cholesky and triangular solves (`blocked_cholesky_solve`, agrees with LAPACK to 2e-11) |
| F14 | fragmentation without a shared component | routed blocks on generalisation / class-incremental streams | comp held-out R^2 0.56 / 0.20 / -0.16 for B = 16 / 64 / 256; Gaussian CI accuracy 0.51-0.78 vs 0.999 | measured (E4/E5); not a lam artefact (sweep) |
