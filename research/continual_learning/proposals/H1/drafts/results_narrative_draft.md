### Reading of the results (each bullet [EMP-ours] unless tagged)

**E0 exactness.** Every exact variant reproduces joint ridge on all data to <= 4.9e-11 absolute (<= 1.2e-11 relative;
the CG variant is the loosest, by its tolerance) and is order/chunk invariant to <= 1.3e-11.

**E2 capacity / saturation (random facts, d = 64).**
- Dense exact memories store exactly D facts: with lam = 1e-6 every fact is retrieved to e <= 1e-7 up to N = D for
  D = 256, 1,024, 4,096 (max e at N = D/2 is 1e-13). Past D the mean error follows the least-squares law (1 - D/N)
  within the seed CI at every checkpoint (D = 4,096: 0.0913 ± 0.0085 at 1.1 D vs 0.0909 predicted; 0.506 ± 0.027 at 2 D
  vs 0.500), and the per-fact eps = 1e-2 retention collapses exactly as T3(b) predicts (0.267 ± 0.017 vs 0.260 at
  1.1 D). Saturation is graceful in the mean and catastrophic per fact.
- Larger lam trades capacity for conditioning: eps-capacity 1.0 D (lam = 1e-6), 0.9 D (1e-3), 0.5-0.9 D (0.1).
- Routed blocks follow the balls-in-bins law to three decimals (D = 65,536, b = 64: mean e 0.0504 ± 0.0012 at N = D vs
  0.050 predicted; b = 256: 0.0251 ± 0.0024 vs 0.025). Their eps-capacity (99% of facts) is 0.75 D for b = 64 and
  between 0.75 and 0.9 D for b = 256 (predicted 0.73 D / 0.86 D), constant from D = 1,024 to D = 65,536, i.e. capacity
  grows linearly in D with persistent bytes linear in D (8 D (b+1)/2). Past saturation the damage is local: at 1.1 D
  routed b = 64 keeps 44% of facts within 1e-2 vs 26% for dense.
- Arrowhead (routed + g global features) removes most of the routing loss: eps-capacity 0.9 (D+g) (vs 0.75 D routed),
  and past saturation its mean error equals the dense least-squares law (0.0924 ± 0.0065 at 1.1 (D+g) vs 0.091): the
  shared global block absorbs block overflows.
- k-of-D WTA (exact sparse LU): capacity *decreases* with sparsity at fixed D: mean e at N = D is 0.001 (k = 128),
  0.052 (k = 32), 0.26-0.37 (k = 8). Sparse WTA codes leave many units rarely or never active (heterogeneous win
  rates), so rank(Z) <= #units ever active < D (T3(e)). Sparsity buys cheap updates, not capacity.
- Low-dimensional keys (d = 8 instead of 64): capacity D is still reached with lam = 1e-6 (eps-capacity 0.9-1.0 D),
  but the feature matrix is much worse conditioned, so at lam = 0.1 the eps-capacity falls to 0-0.25 D (d = 64:
  0.5-0.9 D). Storable facts per D depend on key geometry and on the noise-robustness one can afford (P14, *post hoc*).
- Approximate statistics fail at memorisation: diagonal ("Hebbian") readout over dense relu features has mean error
  26-400 x Var(y) (no error correction, non-zero-mean features); the SDM-like WTA Hebbian readout returns ~Var(y)
  (0.94); Frequent Directions has eps-capacity exactly ell (ell = 512 of D = 1,024: 0.5 D) and degrades past it.

**E3 interference.** The Sherman-Morrison identity holds to <= 6e-8 (worst case at N = D, lam = 1e-6, near-singular
A; <= 1e-10 elsewhere). Below capacity the rms change of stored facts caused by one new fact scales linearly in lam
(9e-10 at lam = 1e-6, 9e-7 at 1e-3, 9e-5 at 0.1, N = D/4), i.e. exactly the O(lam / ||z_perp||^2) null-space law of
T4(iii); as N -> D the novelty ||z_perp||^2/||z||^2 falls (0.11 at N = D/4 -> 7e-4 at 0.99 D; far below the isotropic
1 - N/D because random relu features are strongly anisotropic) and interference rises by 3-4 orders of magnitude; at
and past N = D novelty is 0 and every stored fact moves by ~1e-2 rms per new fact, independent of lam. Raw cosine
overlap between keys is a poor predictor of interference (Spearman 0.01-0.19); the A^{-1}-weighted overlap
z_i^T A^{-1} z_n predicts it exactly. Routed: every stored fact in another block is bit-identical after the update
(24/24 trials); disjoint sparse supports in the exact WTA memory are *not* interference-free (see E3-wta line).

**E6 persistence.** All nine learners (dense, dual, primal, kernel, routed, arrowhead, WTA-CG, FD, MLP + replay) give
bit-identical predictions after state_dict -> pickle -> fresh process -> load, and bit-identical predictions after
resuming training for 5 more tasks. First attempt failed for the dual form: the Gram cache was rebuilt on load with
one large GEMM instead of the original per-task blocks, which changes floating-point summation order; fixed by
persisting the batch boundaries and replaying the original blocking. Batch composition is NOT bit-stable for any
learner: the same input predicted alone vs inside a batch differs by up to 2e-14 (float64) / 6e-7 (fp32 MLP).

**E4 generalisation to unseen combinations (compositional stream, 100 trained tasks, 20 held-out combinations never
trained; 3 seeds; paired differences on identical stream seeds).**
- Larger D helps, up to the kernel limit: held-out R^2 0.592 / 0.813 / 0.864 / 0.892 / 0.902 for D = 256 / 1k / 4k /
  16k / 65k and 0.905 for D = infinity (exact Gaussian-kernel ridge). Paired: D = 65,536 - D = 4,096 = +0.037 ± 0.004
  (prediction P10 "saturates by D ~ 4k" is **falsified**); D = infinity - D = 65,536 = +0.0036 ± 0.0028 (converged).
  Retention is excellent for every exact learner with D >= 1k (forgetting_max <= 0.02; final-vs-diagonal changes are
  the joint optimum moving, T1).
- **Structure beats dimension:** the tensor-product map phi(x) (x) [c, 1] (dx = 512, D = 4,609, same lam/scale as
  the RFF runs) reaches 0.918 held-out, +0.0133 ± 0.0009 over D = infinity and +0.054 ± 0.008 over RFF D = 4,096.
  It is exact ridge with the same storage (raw data, 0.92 MB); the gain comes from encoding "output linear in the
  descriptor", i.e. compositional binding. (*Post hoc* configuration: dx and lam were not tuned on seed 99 beyond
  two values each; the lam = 1e-3 variant is worse, 0.875.)
- Trained MLP + reservoir replay (2 x 256, Adam, tuned on seed 99) at matched persistent memory (buffer holds all
  6,400 samples, 1.31 MB): 0.851 held-out, 0.898 trained; the exact kernel learner is +0.055 ± 0.029 held-out and
  +0.020 ± 0.003 trained above it, TPR +0.068 ± 0.030. With a 10% buffer the MLP drops to 0.826 held-out and its
  forgetting_max triples (0.021 -> 0.061). RFF D = 4,096 vs MLP: +0.014 ± 0.025 (not significant).
- Routed blocks generalise badly: held-out 0.56 / 0.25 / -0.11 for B = 16 / 64 / 256 (3 seeds); routed B = 64 minus
  dense D = 16k: -0.645 ± 0.153. The post-hoc lam sweep on the tuning seed shows this is not a regularisation artefact
  (the best lam is the one used). Each cell sees N/B samples and nothing is shared across cells. Adding a shared
  global block (arrowhead, g = 1,024) recovers most of it (0.77 held-out) but stays below dense D = 1k (0.81).
  P11 confirmed in sign, far larger in size than expected.

**E5 class-incremental (single head, no task ids).** Gaussian 50-task / 100-class stream: every exact dense learner
with D >= 1k reaches 0.996-0.999 final accuracy (forgetting_max <= 0.03); D = 256 0.940. MLP + full replay 0.948
(forgetting_max 0.17), with a 10% buffer 0.54 (forgetting_max 0.81). Split digits: exact D >= 1k 0.989-0.991, MLP +
full replay 0.930 (forgetting_max 0.145), 10% buffer 0.868. Routed blocks lose 3-8 points on digits (0.92-0.96) and
23-49 points on the Gaussian stream (0.51-0.77); the arrowhead recovers digits to 0.971 but not the Gaussian stream
(0.73 at seed 0). Both streams are near ceiling for dense exact learners, so they cannot discriminate D >= 1k.

**E7 sketches on structured streams.** Frequent Directions (exact cross-moment, shifted solve) on D = 4,096 RFF
features, 3 seeds: ell = 1,024 (34 MB) is within 0.01 of the exact primal (134 MB) on all three streams (digits
0.991 vs 0.991, Gaussian CI 0.998 vs 0.999, comp held-out 0.862 vs 0.867); ell = 256 (8.7 MB) costs 0.002 / 0.020 /
0.027; ell = 64 costs 0.019 / 0.125 and collapses on comp (held-out 0.28). Sketches are useful exactly where the
spectrum decays, at a rate set by the stream, and useless for memorisation (E2).

**E8 sparse statistic growth.** For WTA codes over d = 64 Gaussian inputs nnz(S)/D^2 grows with N but much slower than
the uniform-pair prediction (D = 16,384, k = 16, N = 10^5: 0.035 vs 0.091; k = 64, N = 3 x 10^4: 0.128 vs 0.367):
winner-take-all co-activation is geometric (units with distant projection directions rarely co-win). The exact sparse
statistic at D = 65,536, k = 32, N = 3 x 10^4 costs 0.25 GB vs 34 GB dense. P9 ("-> D^2") is not reached within
N <= 10^5; the asymptote is open.

**E9 structural retention.** Part A: 32 protected blocks (~2.5k facts) in a D = 65,536 routed memory, 10^6 new facts
streamed per seed (12.5% rejected because they routed to protected cells), predictions of protected facts compared
bit-for-bit after every 10^4 facts: 0 mismatches in 760,900 comparisons over 3 seeds, block checksums unchanged, and
single-query predictions also bit-identical after the stream. Part B (no protection): a new task confined to a quarter
of the routing cells and drawn from a shifted distribution with a different mapping leaves the 75% of old facts in
untouched cells bit-identical; old facts in touched cells change by 2e-4 rms (joint ridge, below capacity).
