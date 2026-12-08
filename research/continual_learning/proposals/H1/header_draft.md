# H1 — High-Dimensional Analytic Memory (HDAM): proposal, theory and falsification tests

Team ARCH-H1 (CAM Continual Learning Research lab), round 1, 2026-12-08. Scope: DIRECTIVE Part 3, "fixed-size
analytic memory with high-dimensional random nonlinear features". Written only in `proposals/H1/`; no other team's
proposals, `lit/` or `theory/` were read. Builders do not declare success (README rule 7): every claim below is a
hypothesis test with its evidence tag, to be rerun independently.

## 0. Verdict (short)

The hypothesis — *a fixed-size analytic memory over very high-dimensional random features is an interference-free,
exactly joint-equivalent learner whose capacity grows with D rather than with trainable parameters, practical at
D = 4k/16k/65k+* — is **partly confirmed, partly falsified**:

- **Confirmed:** exact joint equivalence for every exact variant (<= 5e-11 vs joint ridge, order/boundary free)
  [THM-ours + EMP-ours]; bit-identical persistence across a fresh process for all nine learners, including resumed
  training [EMP-ours]; bit-exact, structural retention of protected / untouched cells in a routed block memory
  (0 mismatches in ~7.6e5 bit comparisons while 3 x 10^6 new facts were streamed) [THM-ours + EMP-ours].
- **Falsified as stated:**
  (i) *"fixed-size"* — an exact learner over dense random features needs Theta(min(N d, D^2)) state (counting lower
  bound, T2); at D = 65,536 the statistic is 34 GB. Exact *and* linear-in-D storage exists only with structured
  co-activation (one-hot-block routing: D(b+1)/2 numbers).
  (ii) *"capacity grows with D rather than with trainable parameters"* — capacity is rank <= D facts per output, i.e.
  exactly one stored real per trainable readout parameter; combinatorially many sparse codes do not add storable
  content, and sparser WTA codes at fixed D store *less* (T3, E2).
  (iii) *"interference-free"* — true only below capacity (interference = O(lam/||z_perp||^2), measured 1e-9 at
  lam = 1e-6) or across routing cells (exactly 0); at N >= D every stored fact moves by ~1e-2 per new fact, and
  eps-retention collapses as a phase transition at N = D (26% of facts within 1e-2 at 1.1 D, as predicted).
- **Generalisation (E4, 3 seeds, paired):** larger D helps only up to the kernel limit — held-out R^2 on unseen
  combinations 0.59 / 0.81 / 0.86 / 0.89 / 0.90 at D = 256 / 1k / 4k / 16k / 65k and 0.905 at D = infinity
  (D 65k - 4k = +0.037 ± 0.004; D inf - 65k = +0.004 ± 0.003). A *structured* tensor-product feature map
  (D ~ 4.6k) beats every unstructured D including infinity (+0.013 ± 0.001) and a trained MLP + full replay at matched
  persistent memory (+0.068 ± 0.030). Routing fragments data and destroys generalisation (held-out 0.56 -> -0.11 as
  B grows 16 -> 256; class-incremental Gaussian 0.51-0.77 vs 0.999 dense). **Structure, not dimension, is the lever;
  sparse routing buys protection at the cost of sharing.**
- **Practicality:** dense primal 4k yes (0.13 GB, 1.3 s solve), 16k marginal (2.1 GB statistic, 29 s solve; the
  unblocked BLAS/LAPACK calls segfaulted on this >= 2^31-byte matrix and needed a blocked Cholesky), 65k impossible
  under 16 GB (34 GB); the dual
  (raw data) form runs D = 65,536 and 262,144 while N is small; routed blocks run D = 65,536 / 262,144 in
  0.14 / 0.56 GB (0.12 / 0.29 s per 1,024-sample update, b = 256), the arrowhead D = 66,560 in 0.68 GB (E1).

What H1 recommends carrying forward is in §8: a storage-optimal exact hybrid (raw -> statistic) as a component, a
fixed-router block memory as the protected store (the only "forgetting impossible" mechanism found), and
structured (compositional) feature maps instead of larger random ones.
