## 6. Falsifiable predictions and their status

Registered in `proto/*.py` docstrings / T-sections before the corresponding run unless marked *post hoc*.

| # | prediction | test | outcome |
|---|---|---|---|
| P1 | dense exact, lam -> 0: mean retrieval error = (1 - D/N)_+ | E2 | **confirmed** at every checkpoint, D = 256-4,096 (e.g. 0.0913 ± 0.0085 vs 0.0909 at 1.1 D) |
| P2 | per-fact eps = 1e-2 retention past D = P(\|g\| <= sqrt(eps N/(N-D))) | E2 | **confirmed** (0.258-0.267 vs 0.260 at 1.1 D; 0.113 vs 0.112 at 2 D) |
| P3 | routed mean error = balls-in-bins sum E(n_j - b)_+ / N | E2 | **confirmed** to 3 decimals (D = 65,536) |
| P4 | routed eps-capacity 0.73 D (b = 64), 0.86 D (b = 256), independent of D | E2 | **consistent** at grid resolution (0.75 D pass / 0.9 D fail for both b), D = 1k-65k |
| P5 | below capacity, interference ~ lam / \|\|z_perp\|\|^2; at N >= D it is O(1) | E3 | **confirmed**: rms Delta proportional to lam over 5 decades; jumps to ~1e-2 at N = D |
| P6 | routed: facts in other blocks bit-identical after any update | E3, E9 | **confirmed** (24/24 trials; 0 mismatches over 10^6 streamed facts) |
| P7 | disjoint sparse supports still interfere in exact ridge | E3 | **confirmed** (0% of disjoint-support facts unchanged) |
| P8 | FD eps-capacity on random facts = ell | E2 | **confirmed** (ell = 512 of D = 1,024 passes at 0.5 D, fails at 0.75 D) |
| P9 | nnz(S)/D^2 for random-threshold WTA codes -> 1 as N grows | E8 | **not reached** for N <= 10^5: growth is sub-uniform (0.035 vs 0.091 predicted at D = 16k, k = 16, N = 10^5); asymptote open |
| P10 | unseen-combination R^2 saturates by D ~ 4,096 (D = 65,536 within CI of D = 4,096) | E4 | **falsified**: +0.037 ± 0.004 from 4k to 65k; saturation only at the kernel limit (65k vs inf: +0.004 ± 0.003) |
| P11 | routed blocks generalise worse than dense of equal D; arrowhead recovers most of it | E4, E5 | **first half confirmed, far stronger than expected** (comp held-out 0.56 / 0.20 / -0.16 for B = 16 / 64 / 256; not a lam artefact); **second half only on digits** (0.971 vs 0.991), not on the Gaussian CI stream (0.73) |
| P12 *post hoc* | smaller k at fixed D lowers capacity (rank limited by rarely-winning units) | E2-wta | observed; needs a registered retest with balanced (fixed-rate) winners |
| P14 *post hoc* | low-dimensional keys (d = 8) lower the eps-capacity at fixed lam (worse conditioning) | E2-d8 | observed: 0-0.25 D vs 0.5-0.9 D at lam = 0.1; unchanged (0.9-1.0 D) at lam <= 1e-3 |
| P13 *post hoc* | a tensor-product (descriptor (x) input) feature map beats unstructured random features of any D, including D = infinity | E4 | **observed** (+0.0133 ± 0.0009 held-out vs D = inf); needs a registered rerun on new streams |

Open challenges to the theory (each would falsify a T-statement): an exactly joint-equivalent learner over dense
random features with o(D^2) state when N >> D^2 (T2); a fixed-feature linear readout storing more than D generic
real-valued facts exactly (T3); a routed-block update that changes a prediction in an untouched block on the same
build and query path (T7).
