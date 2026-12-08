# H1 — High-Dimensional Analytic Memory (HDAM): proposal, theory and falsification tests

Team ARCH-H1 (CAM Continual Learning Research lab), round 1, 2026-12-08. Scope: DIRECTIVE Part 3, "fixed-size
analytic memory with high-dimensional random nonlinear features". Written only in `proposals/H1/`; no other team's
proposals, `lit/` or `theory/` were read. Builders do not declare success (README rule 7): every claim below is a
hypothesis test with its evidence tag, to be rerun independently.

Final assembly (session 2, H1-FIN, editor only): the section drafts of 12:22-13:10 were folded in, the result tables
below are `results/SUMMARY.md` regenerated from the raw JSON after the last run (13:02), and numbers that disagreed
with the raw data were corrected; every change is listed in `FINALIZATION.md`. No claim was added or removed.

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
  B grows 16 -> 256; class-incremental Gaussian 0.51-0.78 vs 0.999 dense). **Structure, not dimension, is the lever;
  sparse routing buys protection at the cost of sharing.**
- **Practicality:** dense primal 4k yes (0.13 GB, 1.3 s solve), 16k marginal (2.1 GB statistic, 29 s solve; the
  unblocked BLAS/LAPACK calls segfaulted on this >= 2^31-byte matrix and needed a blocked Cholesky), 65k impossible
  under 16 GB (34 GB); the dual
  (raw data) form runs D = 65,536 and 262,144 while N is small; routed blocks run D = 65,536 / 262,144 in
  0.14 / 0.56 GB (0.12 / 0.29 s per 1,024-sample update, b = 256), the arrowhead D = 66,560 in 0.68 GB (E1).

What H1 recommends carrying forward is in §8: a storage-optimal exact hybrid (raw -> statistic) as a component, a
fixed-router block memory as the protected store (the only "forgetting impossible" mechanism found), and
structured (compositional) feature maps instead of larger random ones.

## 1. The hypothesis, decomposed into falsifiable claims

Operator hypothesis (as assigned): *a FIXED-SIZE analytic memory over very high-dimensional random (and/or sparse,
structured) nonlinear features is an interference-free, exactly joint-equivalent learner whose capacity grows with
feature dimension D rather than with trainable parameters, and it can be made practical at D = 4,096 / 16,384 /
65,536+.* We split it into six claims and state the verdict reached in this round.

| id | claim | verdict | evidence |
|---|---|---|---|
| H1.a | exact joint equivalence (order/boundary-free) | **holds** for every exact variant, to 5e-11 | T1, E0 |
| H1.b | interference-free | **conditional**: zero only below capacity (lam -> 0) or across routing cells (bitwise); at/after saturation interference is unavoidable and global for dense features | T4, E3, E9 |
| H1.c | fixed size | **false for dense features**: exactness needs Theta(min(N d, D^2)) state (lower bound); **true with structured co-activation** (routed blocks: D(b+1)/2) | T2, E1, E8 |
| H1.d | capacity grows with D rather than with trainable parameters | **false**: capacity = rank <= D facts per output = trainable parameters / m (one real per parameter); sparsity k cannot raise it (k-of-D WTA sparsity lowered it) | T3, E2 |
| H1.e | practical at 4k/16k/65k+ | dense primal: 4k yes, 16k marginal (2.1 GB S, 29 s solve, blocked Cholesky needed), 65k impossible (34 GB S); dual: any D while N is small (65k and 262k run); routed: 65k / 262k in 0.14 / 0.56 GB; arrowhead D = 66,560 in 0.68 GB | E1, E4 |
| H1.f | larger D improves generalisation and retention | **only up to the kernel limit** (comp held-out R^2 0.59 -> 0.90 from D = 256 to 65k, 0.905 at D = inf; 65k - 4k = +0.037 ± 0.004, inf - 65k = +0.004 ± 0.003); a structured tensor-product map (D ~ 4.6k) beats every D (+0.013 ± 0.001 over D = inf); routing destroys generalisation (held-out 0.56 -> -0.11 for B = 16 -> 256); retention of exact learners is joint-optimal (T1) and near-lossless for every D >= 1k (forgetting_max <= 0.03 on comp / Gaussian CI / digits vs 0.12 / 0.16 / 0.015 at D = 256), with no resolvable trend above 1k (E5 streams at ceiling; D >= 16k evaluated at checkpoints only) | E4, E5 |

## 2. Specification (code: `proto/hdam.py`)

All learners share: a fixed nonlinear map regenerated bit-identically from (kind, seed, sizes) and verified by a
content hash on load; float64 statistics; closed-form readout; no task ids, no boundaries needed; `state_dict` holds
only statistics (+ raw data for the dual form) and configs.

| learner | features | persistent state | update / sample | solve | exactness |
|---|---|---|---|---|---|
| `DenseExact` | D dense random (relu / rff / tanh) | S (D x D), B (D x m) | 2D^2 | Cholesky D^3/3 | exact |
| `HybridExact` | D dense random, generated in 4,096-column chunks | raw (X, Y) while N(d+m) < D(D+1)/2+Dm, else (S, B) | dual: Gram row O(N D) + Cholesky append O(N^2); primal: 2D^2 | dual: two triangular solves + W = Z^T alpha | exact, storage-optimal up to logs (T2) |
| `KernelExact` | D = infinity (Gaussian kernel, the RFF limit) | raw (X, Y) | O(N d) + O(N^2) | as dual | exact kernel ridge |
| `RoutedBlockMemory` (g = 0) | fixed orthogonal-LSH router r(x) in {1..2^bits}; z = e_r (x) phi_b(x); D = 2^bits b | B blocks of (L_j b x b, Bl_j b x m) | 2b^2 | per *dirty* block b^3/3 | exact for this D-dim map; bit-exact protection (T7) |
| arrowhead (g > 0) | [phi_g(x) dense global, routed local] | + G (g x g), C (B x b x g) | 2(b^2 + bg + g^2) | Schur complement, B(b^3/3 + b^2 g + b g^2) + g^3/3 | exact |
| `SparseWTAMemory` | k-of-D winner-take-all of a random projection | sparse S (nnz grows with N), B | k^2 | Jacobi-PCG with certified residual, or sparse LU | exact statistic; certified-approximate solve (T6) |
| `FDSketchRidge` | D dense random | Frequent-Directions sketch Q (ell x D), exact B | amortised O(ell D) | SVD of Q | bounded-approximate (T5) |
| `DiagRidge` / `DiagWTA` | dense / k-of-D binary | diag(S), B | D / k | none | approximate, no bound (Hebbian / SDM-like readout) |
| `make_tpr` (TPR features) | phi(x) (x) [c, 1] for inputs u = [x, c] (descriptor c bound to random features of x), dx = 128 / 512 | as HybridExact | as HybridExact | as HybridExact | exact; encodes "output linear in the descriptor" |
| `MLPReplay` (baseline, `proto/mlp_replay.py`) | trained 2-layer MLP (256 hidden, fp32, Adam) | params + Adam moments + reservoir buffer sized from a byte budget | `iters` Adam steps on [batch + 64 replayed] | - | none |

Router. `LSHRouter` uses `bits` orthonormalised random hyperplanes (data-independent, seeded); for isotropic inputs the
bits are independent fair coins, so block loads are Binomial(N, 2^-bits) (used in T3(c)). Protected blocks (g = 0)
reject samples routed to them (counted).

## 3. Theory (all [THM-ours] unless tagged otherwise; numerical checks referenced as E-numbers)

Notation. Fixed feature map phi: R^d -> R^D (seeded, content-hashed, never trained); z = phi(x). History
h = ((x_i, y_i))_{i<=N}, y in R^m; Z in R^{N x D}, Y in R^{N x m}; S = Z^T Z, B = Z^T Y, A = S + lam I,
W* = A^{-1} B (joint ridge). V := span{ phi(x) phi(x)^T : x in X } (a subspace of symmetric D x D matrices),
K := dim V.

### T1 Exact joint equivalence (sufficient statistic)
W* depends on h only through (S, B), sums over samples; hence any learner that keeps (S, B) (or the raw data, or any
invertible transform) reproduces the joint-ridge model on everything seen, at every time, independent of task order,
chunking and boundaries. Consequence for "forgetting": R[t, i] of an exact learner equals the score of the joint-ridge
model trained on tasks <= t. Exactness therefore guarantees *joint-optimality*, not *non-interference*; old-task
scores change whenever the joint optimum changes (T3, T4). Verified: E0, max |pred - joint| <= 5e-11 for all exact
variants (dense, dual, primal, hybrid, routed, arrowhead, sparse-LU, sparse-CG to tol 1e-12), order/chunk changes
<= 1.3e-11.

### T2 The storage wall is set by the co-activation span K, not by D or by sparsity
(a) Upper bound. S lies in V, so (coordinates of S in a basis of V, B, n) is an exact state of K + Dm + 1 numbers.
For one-hot-block routed features z = e_{r(x)} (x) phi_b(x) (B blocks of b), V is contained in the block-diagonal
matrices: K <= B b(b+1)/2 = D(b+1)/2. For the arrowhead map [phi_g(x), e_r (x) phi_b(x)]: K <= g(g+1)/2 + B(b(b+1)/2 + bg).

(b) Lemma (state must determine S). Let a learner be exactly joint-equivalent: for every history h and every
one-sample continuation (x, y) its predictor equals joint ridge on h.(x, y). Suppose V = Sym(D), or V is the full
algebra of symmetric block-diagonal matrices of a fixed partition (the routed case when each block's outer products
span Sym(b); then I is in V and V is closed under inversion). Then the learner state after h determines (S, B).
Proof. With z = phi(x), q = z^T A^{-1} z and f(z) = z^T W*, Sherman-Morrison gives the post-update prediction at the
same point: f'(z) = (f(z) + q y)/(1 + q) (row vector identity per output). The map y -> f'(z) is affine with slope
q/(1+q), strictly increasing in q >= 0. Two histories with identical states produce identical f and f' for all
continuations, hence identical q(z) = z^T A^{-1} z for every z in phi(X). The quadratic form <A^{-1}, z z^T>
is thus known on a spanning set of V, i.e. P_V(A^{-1}) is determined; when V = Sym(D) this is A^{-1} itself, when V is
an inverse-closed subalgebra A^{-1} lies in V and is again determined. So A, S = A - lam I, and B = A W* are determined. []

(c) Theorem (counting lower bound). Under (b), choose x_1..x_K with z_k z_k^T linearly independent (possible because
V is spanned by such outer products). Histories consisting of n_k copies of (x_k, 0), sum n_k = N, give pairwise
distinct S. Hence any exactly joint-equivalent learner needs at least
    log2 C(N+K-1, K-1) >= max{ (K-1) log2(1 + N/(K-1)),  N log2(1 + (K-1)/N) }  bits
of state after N samples. For dense random features K = D(D+1)/2 (E1-span: measured 300/300 at D = 24), so for
N >= K the state needs Omega(D^2) bits -- no exact "fixed-size" memory is cheaper than the D x D statistic -- while for
N << K the raw history (N log2 K bits on this input alphabet) is the cheaper exact state. The HybridExact learner
(raw data while N(d+m) < D(D+1)/2 + Dm, then primal) attains min(N(d+m), D(D+1)/2 + Dm) reals: optimal up to
log/constant factors. (Remark: for real-valued states, invariance of domain gives the same K for any *continuous*
injective encoding.)

(d) Corollaries. Sparsity alone does not break the wall; *structured* co-activation does. For k-of-D supports, V is
spanned by z z^T over reachable supports: K = (#co-activating pairs) + D (generic values). *Uniformly* random
supports reach every pair as N grows, so the wall returns; block-routed supports keep V block-diagonal forever
(K = D(b+1)/2, independent of N). Winner-take-all supports of a random projection are not uniform: co-activation is
geometric (units whose projection directions are far apart rarely co-win). E1-span at D = 24: routed 82 <= 84,
k = 3 WTA 180-201 < 300; at scale (E8) nnz(S)/D^2 stays well below the uniform-pair prediction (D = 16,384, k = 16,
N = 10^5: 0.035 vs 0.091) but keeps growing; whether it is o(D^2) asymptotically is open [HYP] (Q-H1-1).
Open: the lemma for general V that is not inverse-closed (only the upper bound is proven there).

### T3 Capacity: what D buys, and what it does not
(a) Rank bound. For fixed features and a linear readout, the stored value table on N keys is ZW in col(Z)^m, of
dimension r m with r = rank Z <= min(N, D). Exact retrieval of arbitrary values therefore needs N <= r <= D. Trainable
parameters are exactly D m, so *capacity is one stored real per trainable parameter*: the hypothesis that capacity grows
"with D rather than with trainable parameters" is false for this architecture -- D *is* the trainable size / m.
(b) Saturation law (random values). If Y has iid N(0, s^2) entries independent of the keys, then
min_W ||ZW - Y||_F^2 = ||P_perp Y||_F^2 ~ s^2 chi^2_{(N-r)m}, so the least-squares (lam -> 0) mean retrieval error is
E e = s^2 (1 - r/N) >= s^2 (1 - D/N); ridge lam > 0 is never lower. Per fact, the residual is N(0, s^2 (1 - h_ii))
(h_ii leverage, mean r/N); with near-uniform leverage, the fraction of facts with e <= eps past saturation is
P(|g| <= sqrt(eps N/(N-D))), g ~ N(0,1). Prediction at N = 1.1 D, eps = 1e-2: 0.26; at N = 2D: 0.11.
So saturation is *graceful in the mean* but a *phase transition in per-fact eps-retention*: every stored fact degrades
at once, as soon as N > D.
(c) Routed blocks. Blocks are independent least-squares problems; with loads n_j ~ Bin(N, 1/B),
E e = s^2 sum_j E(n_j - b)_+ / N, and the damage is confined to overflowing blocks. The eps-capacity (99% of facts
within eps) is therefore < D by the balls-in-bins margin ~ sqrt(b)/b relative: predicted 0.86 D for b = 256 and
0.73 D for b = 64 (Poisson loads), measured between 0.75 D and 0.9 D (0.9 D at D = 1,024), and 0.75 D (0.5 D at
D = 16,384, where one seed kept 98.6% of facts at 0.75 D) (E2 checkpoint grid).
(d) Representations vs durable information. The number of distinct addresses is combinatorial (C(D, k) k-sparse codes;
up to 2^bits routing cells), but the retrievable content is bounded by the readout's degrees of freedom r m <= D m
reals (<= p D m bits at p-bit precision). The persistent statistic S carries ~D^2/2 further numbers that are *not*
retrievable content: they encode the geometry of past keys, which is what makes a non-interfering exact update possible.
Storage efficiency for pure memorisation (d = 64, m = 1, raw fact = 520 B float64): dense exact D = 4096 costs
16.4 kB of (packed) persistent state per storable fact, routed b = 256 about 1.2 kB/fact packed (2.4 kB as stored,
at its 0.86 D eps-capacity), a raw replay buffer 0.52 kB/fact.
Exact analytic memories are *less* storage-efficient than replay for memorisation; they win only when N >> D
(structured streams, where (S, B) compresses an unbounded history) and on per-update compute (O(D^2) or O(b^2),
independent of N).

(e) Sparse codes. For k-of-D codes rank(Z) <= #{units active at least once} and, numerically, the number of units
whose activation statistics are not negligible. Winner-take-all over a random projection with random thresholds has
heterogeneous win rates, so at fixed D a smaller k leaves more units (almost) unused: capacity *drops* with sparsity
(E2-wta). Sparsity reduces update cost (k^2 per sample) and query cost, not the storable amount.

### T4 Interference of a new fact: exact identity, null-space limit, saturation
Adding (z_n, y_n) changes the prediction on any stored key z_i by exactly
    Delta_i = z_i^T A^{-1} z_n / (1 + z_n^T A^{-1} z_n) * (y_n - f(z_n))                       (Sherman-Morrison)
(i) Routed blocks: A^{-1} is block-diagonal, so Delta_i = 0 for every key in another block -- and in the implementation
the other blocks' arrays are never written, so the predictions are bit-identical (E3, E9).
Arrowhead: the shared global block couples all cells; Delta_i != 0 in general.
(ii) Disjoint sparse supports do NOT imply zero interference: A^{-1} couples all features in the same connected
component of the co-activation graph (E3-wta: facts with support disjoint from the new key still move).
(iii) Null-space limit. Let R = span(Z_old), z_n = z_par + z_perp. A commutes with the projector onto R, so
z_i^T A^{-1} z_n = z_i^T A^{-1} z_par (bounded as lam -> 0) while z_n^T A^{-1} z_n >= ||z_perp||^2 / lam. Hence for
every stored key, |Delta_i| = O(lam |e_n| / ||z_perp||^2) -> 0: below capacity, exact ridge with small lam *is* an
orthogonal-projection (OWM-like) learner, and interference is controlled by the "novelty" ||z_perp||^2.
(iv) Saturation. When N >= D (or the features' numerical rank is exhausted), z_perp -> 0 and
Delta_i -> z_i^T (Z^T Z)^+ z_n / (z_n^T (Z^T Z)^+ z_n) e_n = O(1): interference becomes unavoidable and the memory
performs the least-squares compromise of T3(b).

### T5 Matrix sketches: bounded, but the bound is useless for memorisation
Frequent Directions keeps Q (ell x D) with 0 <= S - Q^T Q <= delta I, delta = total shrinkage
<= ||Z - Z_k||_F^2 / (ell - k) for every k < ell [THM-src Ghashami, Liberty, Phillips, Woodruff, SIAM J. Comput. 2016,
Thm 1.1]. Keeping B exact and solving with A' = Q^T Q + (lam + delta) I ("shifted", so A <= A' <= A + delta I):
    ||W' - W*||_2 <= delta ||B||_2 / (lam (lam + delta))   (unshifted: delta ||B||_2 / lam^2).
Proof: W' - W* = A'^{-1}(A - A')A^{-1} B with ||A' - A|| <= delta, ||A^{-1}|| <= 1/lam, ||A'^{-1}|| <= 1/(lam+delta). []
Exact characterisation: with Q = U Sigma V^T, W' = V diag(1/(sigma^2+lam+delta)) V^T B + (I - VV^T) B/(lam+delta):
inside the sketch the memory is ridge, outside it degenerates to a Hebbian correlation memory B/(lam+delta).
For random facts (flat spectrum) delta grows linearly in N past ell, so the eps-capacity is ell, not D (E2-approx).
For smooth streams with fast spectral decay delta stays small and the sketch is near-exact (E7).

### T6 Exact sparse statistic + certified iterative solve
With S stored exactly (sparse), any approximate solution W_t has computable residual R_t = B - A W_t and
||W_t - W*||_F <= ||R_t||_F / lambda_min(A) <= ||R_t||_F / lam; per query |f_t(z) - f*(z)| <= ||z|| ||R_t||_F / lam.
This is an a-posteriori certificate (no spectral assumption); CG iteration counts grow with sqrt(kappa),
kappa <= (lambda_max(S) + lam)/lam, so small lam (needed for memorisation) makes certified solves slow.

### T7 Bit-exact protection in the routed memory (the only mechanism here with "forgetting impossible")
Program invariant (by inspection of RoutedBlockMemory.observe/_solve/predict, g = 0): a training batch writes only
L[j], Bl[j], cnt[j] for blocks j that receive a routed sample and are not protected; the prediction for x reads only
r(x), phi_b(x), and W_{r(x)} = cho_solve(L_j + lam I, Bl_j). Hence, if block j receives no write, every prediction for
an input routed to j is a deterministic function of unchanged arrays. Conditions for bit-identity: same binary,
BLAS/LAPACK build, thread count and CPU ISA (floating-point determinism), the same query batching (E6: predictions of
the same input in a batch vs alone differ in the last bits for every learner, including MLPs: up to 2.3e-14 in float64,
8.2e-12 for the exact kernel learner, 6e-7 for the fp32 MLP -- so a protected query must use a canonical evaluation
path), and no memory/storage corruption (detected by per-block sha256 checksums).
Under these conditions the probability that learning changes a protected prediction is 0, not 1e-12. The residual
risk is hardware/software fault, outside the learning rule. Price: protected blocks reject new data (zero plasticity
in those cells); new conflicting knowledge needs unprotected cells, i.e. spare capacity.
Statistical side (E9): 0 mismatches in 760,900 bit-comparisons (3 seeds) bounds the per-check failure rate below
3/n ~ 3.9e-6 (rule of three, treating checks as independent, which they are not) -- a 1e-12 claim can never be
established empirically at this scale (it would need ~3e12 independent checks); it rests on the structural argument
above.

### T8 Generalisation is set by the kernel limit, not by D
For RFF features z.z' -> k(x,x') = exp(-s^2 |x-x'|^2/(2d)) + 1 entrywise at rate O(D^{-1/2}) [THM-src Rahimi & Recht,
NIPS 2007]; measured max Gram error 0.091, 0.053, 0.024, 0.013, 0.0062 at D = 1k, 4k, 16k, 65k, 262k (E1 T8 check,
3 seeds: halves per 4x D). The exact learner therefore converges to kernel ridge (D = infinity) and D is an
approximation parameter, not a capacity-for-generalisation parameter. The convergence of *predictions* is slow when lam
is small, because ridge amplifies Gram errors by up to ~1/lam: relative prediction gap 0.026 (lam = 1) but 0.063
(lam = 0.01) at D = 262,144. Under the assumptions of [THM-src Rudi & Rosasco, NIPS 2017] O(sqrt(n) log n) random
features already give O(1/sqrt(n)) learning *rates*; that statement concerns rates, not constants, and our
pre-registered reading of it (P10: "saturation by D ~ 4k at n = 6,400") was falsified in E4 -- the small tuned lam
(0.01) keeps finite-D RFF measurably below the kernel limit until D ~ 65k.

## 4. Experiments

Environment: `/workspace/venvs/clr/bin/python` (numpy 2.5.4, scipy 1.18.1, torch 2.14.1+cpu, OpenBLAS 0.3.34),
`taskset -c 48-55,96-103`, 2 BLAS threads per process, <= 16 GB RSS per process, CPUs shared with ~17 other agents
(wall times are therefore only indicative). All results are `[EMP-ours]`; raw JSON in `proposals/H1/results/`,
logs in `proposals/H1/logs/`, tables regenerated by `python proto/analyze.py` -> `results/SUMMARY.md`.
Seeds: 0, 1, 2 for every reported number (hyper-parameters chosen on stream seed 99 only). CIs: two-sided 95%
t-interval over seeds (`clr.metrics.mean_ci`), reported as mean ± half-width; with n = 3 the t factor is 4.30, so CIs
are wide by construction.

| id | question | script | stream / data |
|---|---|---|---|
| E0 | exactness vs joint ridge, order/chunk invariance | `exp_exactness.py` | compositional (T=12) + random facts |
| E1 | storage wall: formulas, measured time/RSS at D = 4k ... 262k, span dimension K | `exp_storage.py formulas|measure|span` | Gaussian inputs d = 64, m = 10 |
| E2 | capacity / saturation vs D, b, k, sketch size | `exp_capacity.py <group> 0,1,2 <d>` | random facts, x ~ N(0, I_d), y ~ N(0, 1) |
| E3 | interference of one new fact vs load, lam, overlap | `exp_interference.py` | random facts d = 64 |
| E4 | generalisation to unseen combinations and retention vs D; MLP + replay | `exp_generalize.py comp <group>` | `compositional_nonlinear` T = 100 (+20 held-out combos, never trained) |
| E5 | class-incremental retention vs D; MLP + replay | `exp_generalize.py cigauss|digits <group>` | `gaussian_class_incremental` (50 tasks, 100 classes), `digits_split` |
| E6 | persistence: fresh-process bit identity, resume equivalence, batch composition | `persist_test.py` | compositional T = 15 |
| E7 | sketches on a structured stream | `exp_generalize.py comp|cigauss sketch` | as E4/E5 |
| E8 | nnz(S) growth for k-of-D WTA features | `exp_storage.py nnz` | Gaussian d = 64 |
| E9 | bit-exact retention of protected / untouched blocks over 10^6 new facts | `exp_protect.py` | random facts d = 64, D = 65,536 |

Definition of failure used for retention (E2, E9): a stored fact is *retained at eps* if its squared retrieval error
over Var(y) is <= eps (eps = 1e-2 and 1e-4 reported); a protected fact is *bit-retained* if the 64-bit pattern of its
prediction (same canonical query path) equals the pattern recorded before the stream.

### Result tables (generated by `proto/analyze.py`, copied from `results/SUMMARY.md`)

### E0 exactness (max over seeds; compositional T=12 + random facts)
| learner | max abs diff vs joint ridge (QR) | max rel diff | max abs diff reversed order + 1 batch/task |
|---|---|---|---|
| dense[relu256,lam=0.01] | 2.7e-12 | 8.2e-13 | 2.7e-12 |
| hybrid[rff300,lam=0.01] | 2.6e-12 | 8.3e-13 | 4.2e-12 |
| routed[relu,B=8,b=32,g=0,lam=0.01] | 1.8e-13 | 4.7e-14 | 2.1e-13 |
| routed[relu,B=8,b=32,g=64,lam=0.01] | 4.6e-13 | 1.4e-13 | 8.6e-13 |
| wta[D=512,k=16,lam=0.01] | 4.9e-11 | 1.2e-11 | 1.3e-11 |
| dense[relu256,lam=0.001] | 7.6e-13 | 2.8e-13 | 1.4e-12 |
| routed[relu,B=4,b=64,g=0,lam=0.001] | 1.9e-13 | 6.9e-14 | 3.4e-13 |
| routed[relu,B=4,b=64,g=32,lam=0.001] | 1.4e-13 | 5.3e-14 | 1.7e-13 |

### E1 measured storage/time (2 BLAS threads, shared CPUs; 1,024-sample updates, m = 10 outputs)
| structure | D | persistent GB | update s / 1024 samples | solve+predict s | peak RSS GB (cumulative max of the measuring process) | active FLOPs/query |
|---|---|---|---|---|---|---|
| dense | 4096 | 0.135 | 0.71 | 1.34 | 0.51 | 606208 |
| dense | 16384 | 2.149 | 7.58 | 29.06 | 4.92 | 2424832 |
| routed_b256 | 65536 | 0.139 | 0.12 | 0.39 | 4.92 | 38912 |
| routed_b256 | 262144 | 0.558 | 0.29 | 1.51 | 4.92 | 39168 |
| arrow_b256_g1024 | 66560 | 0.685 | 0.55 | 39.24 | 4.92 | 190464 |
| wta_k32_cg | 65536 | 0.034 | 3.54 | 16.15 | 4.92 | 8389248 |
| dense | 65536 | 34.4 (S alone) | not run: S alone = 34.4 GB float64 > 16 GB process cap | | | |

### E8 nnz(S) growth for k-of-D WTA features (d = 64 Gaussian inputs)
| D | k | N | nnz/D^2 | uniform-pair prediction 1-exp(-N k^2/D^2) | sparse GB | dense GB |
|---|---|---|---|---|---|---|
| 16384 | 16 | 1000 | 0.0009 | 0.0010 | 0.003 | 2.15 |
| 16384 | 16 | 3000 | 0.0024 | 0.0029 | 0.008 | 2.15 |
| 16384 | 16 | 10000 | 0.0067 | 0.0095 | 0.022 | 2.15 |
| 16384 | 16 | 30000 | 0.0158 | 0.0282 | 0.051 | 2.15 |
| 16384 | 16 | 100000 | 0.0354 | 0.0910 | 0.114 | 2.15 |
| 16384 | 64 | 1000 | 0.0124 | 0.0151 | 0.040 | 2.15 |
| 16384 | 64 | 3000 | 0.0301 | 0.0447 | 0.097 | 2.15 |
| 16384 | 64 | 10000 | 0.0690 | 0.1415 | 0.222 | 2.15 |
| 16384 | 64 | 30000 | 0.1284 | 0.3673 | 0.413 | 2.15 |
| 65536 | 32 | 1000 | 0.0002 | 0.0002 | 0.012 | 34.36 |
| 65536 | 32 | 3000 | 0.0007 | 0.0007 | 0.034 | 34.36 |
| 65536 | 32 | 10000 | 0.0019 | 0.0024 | 0.100 | 34.36 |
| 65536 | 32 | 30000 | 0.0049 | 0.0071 | 0.253 | 34.36 |

### T8 check: RFF exact ridge (dual) vs Gaussian-kernel ridge (D = inf), N = 300, d = 16, 3 seeds
| lam | D | max rel. prediction gap | max abs Gram error |
|---|---|---|---|
| 1 | 1024 | 0.3318 ± 0.1494 | 0.0908 ± 0.0290 |
| 1 | 4096 | 0.1703 ± 0.0353 | 0.0530 ± 0.0223 |
| 1 | 16384 | 0.0854 ± 0.0238 | 0.0242 ± 0.0009 |
| 1 | 65536 | 0.0508 ± 0.0226 | 0.0134 ± 0.0018 |
| 1 | 262144 | 0.0258 ± 0.0096 | 0.0062 ± 0.0013 |
| 0.01 | 1024 | 0.9507 ± 0.3420 | 0.0908 ± 0.0290 |
| 0.01 | 4096 | 0.4662 ± 0.3407 | 0.0530 ± 0.0223 |
| 0.01 | 16384 | 0.1996 ± 0.0869 | 0.0242 ± 0.0009 |
| 0.01 | 65536 | 0.1218 ± 0.1313 | 0.0134 ± 0.0018 |
| 0.01 | 262144 | 0.0633 ± 0.0538 | 0.0062 ± 0.0013 |

### E1-span: K = dim span{z z^T} (exact-state size, T2) at D = 24
| features | K measured | D(D+1)/2 | B b(b+1)/2 |
|---|---|---|---|
| dense_relu | 300 | 300 | 84 |
| routed_B4_b6 | 82 | 300 | 84 |
| wta_k3_binary | 180 | 300 | 84 |
| wta_k3_valued | 201 | 300 | 84 |

### E2 capacity and saturation on random facts (3 seeds, mean ± 95% CI half-width)
e = squared retrieval error / Var(y) over all stored facts. Prediction columns: dense least squares (1-D/N)_+ ; routed balls-in-bins; per-fact P(e<=1e-2) = P(|g| <= sqrt(0.01 N/(N-D))).

**E2_capacity_approx_d64.json**

| config | seeds | eps-capacity (largest rho with >=99% facts e<=1e-2, all seeds) | mean e @1.0D | mean e @1.1D (pred) | frac e<=1e-2 @1.1D (pred) | mean e @2D (pred) | max e @0.5D |
|---|---|---|---|---|---|---|---|
| diag-D1024 | 3 | 0.00 D | 26.1619 ± 70.2659 | 19.2945 ± 58.1497 (0.091) | 0.019 ± 0.043 (0.260) | 20.8351 ± 9.0638 (0.500) | 1.2e+03 |
| diagwta-D1024-k32 | 3 | 0.00 D | 0.9385 ± 0.1131 | 0.9493 ± 0.0989 (0.091) | 0.078 ± 0.006 (0.260) | 0.9742 ± 0.0493 (0.500) | 1.4e+01 |
| fd-D1024-ell128 | 3 | 0.00 D | 0.7295 ± 0.0378 | 0.7614 ± 0.0353 (0.091) | 0.087 ± 0.024 (0.260) | 0.8685 ± 0.0488 (0.500) | 7.2e+00 |
| fd-D1024-ell512 | 3 | 0.50 D | 0.3272 ± 0.0162 | 0.3887 ± 0.0238 (0.091) | 0.126 ± 0.028 (0.260) | 0.6346 ± 0.0417 (0.500) | 5.8e-11 |
| diag-D4096 | 3 | 0.00 D | 344.3772 ± 375.9525 | 230.9240 ± 135.1437 (0.091) | 0.000 ± 0.000 (0.260) | 161.7446 ± 370.4011 (0.500) | 3.4e+03 |
| diagwta-D4096-k32 | 3 | 0.00 D | 0.9620 ± 0.0429 | 0.9695 ± 0.0612 (0.091) | 0.082 ± 0.004 (0.260) | 0.9822 ± 0.0572 (0.500) | 1.8e+01 |
| fd-D4096-ell512 | 3 | 0.00 D | 0.7487 ± 0.0244 | 0.7747 ± 0.0387 (0.091) | 0.094 ± 0.018 (0.260) | 0.8722 ± 0.0536 (0.500) | 7.6e+00 |
| fd-D4096-ell2048 | 3 | 0.50 D | 0.3462 ± 0.0219 | 0.4043 ± 0.0321 (0.091) | 0.127 ± 0.016 (0.260) | 0.6547 ± 0.0378 (0.500) | 4.0e-09 |

**E2_capacity_arrow_d64.json**

| config | seeds | eps-capacity (largest rho with >=99% facts e<=1e-2, all seeds) | mean e @1.0D | mean e @1.1D (pred) | frac e<=1e-2 @1.1D (pred) | mean e @2D (pred) | max e @0.5D |
|---|---|---|---|---|---|---|---|
| arrow-D4096+g256-b64 | 3 | 0.90 D | 0.0223 ± 0.0178 | 0.0924 ± 0.0065 (0.091 / bb 0.150) | 0.355 ± 0.076 (0.260) | 0.4964 ± 0.0189 (0.500) | 2.4e-12 |
| arrow-D16384+g512-b256 | 3 | 0.90 D | 0.0105 ± 0.0043 | 0.0940 ± 0.0073 (0.091 / bb 0.119) | 0.291 ± 0.011 (0.260) | 0.4987 ± 0.0085 (0.500) | 4.2e-13 |

**E2_capacity_dense_d64.json**

| config | seeds | eps-capacity (largest rho with >=99% facts e<=1e-2, all seeds) | mean e @1.0D | mean e @1.1D (pred) | frac e<=1e-2 @1.1D (pred) | mean e @2D (pred) | max e @0.5D |
|---|---|---|---|---|---|---|---|
| dense-relu-D256-lam1e-06 | 3 | 1.00 D | 0.0000 ± 0.0000 | 0.0812 ± 0.1206 (0.089) | 0.318 ± 0.319 (0.263) | 0.5213 ± 0.1355 (0.500) | 1.4e-13 |
| dense-relu-D256-lam0.001 | 3 | 0.90 D | 0.0017 ± 0.0032 | 0.0812 ± 0.1206 (0.089) | 0.318 ± 0.326 (0.263) | 0.5213 ± 0.1355 (0.500) | 1.4e-07 |
| dense-relu-D256-lam0.1 | 3 | 0.50 D | 0.0245 ± 0.0221 | 0.0887 ± 0.1195 (0.089) | 0.280 ± 0.271 (0.263) | 0.5214 ± 0.1355 (0.500) | 1.3e-03 |
| dense-relu-D1024-lam1e-06 | 3 | 1.00 D | 0.0000 ± 0.0000 | 0.0962 ± 0.0366 (0.091) | 0.259 ± 0.021 (0.260) | 0.4959 ± 0.0421 (0.500) | 2.6e-14 |
| dense-relu-D1024-lam0.001 | 3 | 0.90 D | 0.0013 ± 0.0015 | 0.0962 ± 0.0366 (0.091) | 0.258 ± 0.024 (0.260) | 0.4959 ± 0.0421 (0.500) | 2.6e-08 |
| dense-relu-D1024-lam0.1 | 3 | 0.75 D | 0.0228 ± 0.0053 | 0.0985 ± 0.0369 (0.091) | 0.257 ± 0.008 (0.260) | 0.4959 ± 0.0421 (0.500) | 2.6e-04 |
| dense-relu-D4096-lam1e-06 | 3 | 1.00 D | 0.0000 ± 0.0000 | 0.0913 ± 0.0085 (0.091) | 0.267 ± 0.017 (0.260) | 0.5063 ± 0.0270 (0.500) | 1.3e-14 |
| dense-relu-D4096-lam0.001 | 3 | 0.90 D | 0.0013 ± 0.0011 | 0.0913 ± 0.0085 (0.091) | 0.267 ± 0.015 (0.260) | 0.5063 ± 0.0270 (0.500) | 1.3e-08 |
| dense-relu-D4096-lam0.1 | 3 | 0.90 D | 0.0169 ± 0.0021 | 0.0927 ± 0.0085 (0.091) | 0.267 ± 0.009 (0.260) | 0.5064 ± 0.0270 (0.500) | 1.3e-04 |

**E2_capacity_dense_d8.json**

| config | seeds | eps-capacity (largest rho with >=99% facts e<=1e-2, all seeds) | mean e @1.0D | mean e @1.1D (pred) | frac e<=1e-2 @1.1D (pred) | mean e @2D (pred) | max e @0.5D |
|---|---|---|---|---|---|---|---|
| dense-relu-D256-lam1e-06 | 3 | 0.90 D | 0.0012 ± 0.0050 | 0.0826 ± 0.0550 (0.089) | 0.320 ± 0.122 (0.263) | 0.4725 ± 0.2080 (0.500) | 1.9e-10 |
| dense-relu-D256-lam0.001 | 3 | 0.90 D | 0.0105 ± 0.0062 | 0.0834 ± 0.0564 (0.089) | 0.324 ± 0.100 (0.263) | 0.4725 ± 0.2080 (0.500) | 1.8e-04 |
| dense-relu-D256-lam0.1 | 3 | 0.00 D | 0.1154 ± 0.0493 | 0.1586 ± 0.0893 (0.089) | 0.224 ± 0.070 (0.263) | 0.4785 ± 0.2022 (0.500) | 6.0e-01 |
| dense-relu-D1024-lam1e-06 | 3 | 0.90 D | 0.0007 ± 0.0022 | 0.0774 ± 0.0620 (0.091) | 0.317 ± 0.097 (0.260) | 0.5068 ± 0.0448 (0.500) | 2.6e-11 |
| dense-relu-D1024-lam0.001 | 3 | 0.90 D | 0.0100 ± 0.0064 | 0.0780 ± 0.0618 (0.091) | 0.314 ± 0.078 (0.260) | 0.5068 ± 0.0448 (0.500) | 2.6e-05 |
| dense-relu-D1024-lam0.1 | 3 | 0.00 D | 0.1022 ± 0.0513 | 0.1421 ± 0.0687 (0.091) | 0.238 ± 0.058 (0.260) | 0.5088 ± 0.0451 (0.500) | 1.3e-01 |
| dense-relu-D4096-lam1e-06 | 3 | 1.00 D | 0.0006 ± 0.0012 | 0.0917 ± 0.0095 (0.091) | 0.277 ± 0.013 (0.260) | 0.5059 ± 0.0070 (0.500) | 6.3e-12 |
| dense-relu-D4096-lam0.001 | 3 | 0.90 D | 0.0079 ± 0.0002 | 0.0918 ± 0.0096 (0.091) | 0.278 ± 0.012 (0.260) | 0.5060 ± 0.0071 (0.500) | 6.3e-06 |
| dense-relu-D4096-lam0.1 | 3 | 0.25 D | 0.0751 ± 0.0161 | 0.1282 ± 0.0100 (0.091) | 0.238 ± 0.008 (0.260) | 0.5070 ± 0.0073 (0.500) | 4.7e-02 |

**E2_capacity_routed_d64.json**

| config | seeds | eps-capacity (largest rho with >=99% facts e<=1e-2, all seeds) | mean e @1.0D | mean e @1.1D (pred) | frac e<=1e-2 @1.1D (pred) | mean e @2D (pred) | max e @0.5D |
|---|---|---|---|---|---|---|---|
| routed-D1024-b64 | 3 | 0.75 D | 0.0429 ± 0.0580 | 0.0944 ± 0.0442 (0.091 / bb 0.104) | 0.433 ± 0.152 (0.260) | 0.5001 ± 0.0370 (0.500) | 8.7e-12 |
| routed-D1024-b256 | 3 | 0.90 D | 0.0260 ± 0.0338 | 0.0999 ± 0.0146 (0.091 / bb 0.091) | 0.335 ± 0.205 (0.260) | 0.5076 ± 0.0427 (0.500) | 3.1e-13 |
| routed-D4096-b64 | 3 | 0.75 D | 0.0514 ± 0.0182 | 0.1108 ± 0.0240 (0.091 / bb 0.105) | 0.425 ± 0.022 (0.260) | 0.5117 ± 0.0306 (0.500) | 9.6e-12 |
| routed-D4096-b256 | 3 | 0.75 D | 0.0228 ± 0.0057 | 0.0909 ± 0.0220 (0.091 / bb 0.092) | 0.317 ± 0.050 (0.260) | 0.5014 ± 0.0283 (0.500) | 3.5e-13 |
| routed-D16384-b64 | 3 | 0.50 D | 0.0502 ± 0.0122 | 0.1056 ± 0.0037 (0.091 / bb 0.106) | 0.440 ± 0.028 (0.260) | 0.5005 ± 0.0091 (0.500) | 1.1e-10 |
| routed-D16384-b256 | 3 | 0.75 D | 0.0230 ± 0.0051 | 0.0914 ± 0.0064 (0.091 / bb 0.092) | 0.328 ± 0.032 (0.260) | 0.5022 ± 0.0188 (0.500) | 5.9e-13 |
| routed-D65536-b64 | 3 | 0.75 D | 0.0504 ± 0.0012 | 0.1059 ± 0.0031 (0.091 / bb 0.106) | 0.440 ± 0.011 (0.260) | 0.5002 ± 0.0036 (0.500) | 7.1e-11 |
| routed-D65536-b256 | 3 | 0.75 D | 0.0251 ± 0.0024 | 0.0943 ± 0.0015 (0.091 / bb 0.092) | 0.334 ± 0.027 (0.260) | 0.5009 ± 0.0037 (0.500) | 9.3e-13 |

**E2_capacity_wta_d64.json**

| config | seeds | eps-capacity (largest rho with >=99% facts e<=1e-2, all seeds) | mean e @1.0D | mean e @1.1D (pred) | frac e<=1e-2 @1.1D (pred) | mean e @2D (pred) | max e @0.5D |
|---|---|---|---|---|---|---|---|
| wta-D1024-k8 | 3 | 0.50 D | 0.2580 ± 0.0730 | 0.3062 ± 0.0883 (0.091) | 0.247 ± 0.046 (0.260) | 0.5752 ± 0.0330 (0.500) | 7.0e-12 |
| wta-D1024-k32 | 3 | 0.90 D | 0.0520 ± 0.0336 | 0.1354 ± 0.0450 (0.091) | 0.252 ± 0.027 (0.260) | 0.5201 ± 0.0657 (0.500) | 4.7e-14 |
| wta-D1024-k128 | 3 | 0.90 D | 0.0010 ± 0.0027 | 0.0993 ± 0.0364 (0.091) | 0.258 ± 0.055 (0.260) | 0.5032 ± 0.0541 (0.500) | 7.5e-15 |
| wta-D4096-k8 | 3 | 0.50 D | 0.3639 ± 0.0336 | 0.4108 ± 0.0557 (0.091) | 0.245 ± 0.031 (0.260) | 0.6362 ± 0.0430 (0.500) | 7.5e-10 |
| wta-D4096-k32 | 3 | 0.75 D | 0.1228 ± 0.0029 | 0.1997 ± 0.0169 (0.091) | 0.232 ± 0.008 (0.260) | 0.5378 ± 0.0480 (0.500) | 1.2e-13 |

Balls-in-bins eps-capacity prediction (99% of facts in non-overflowing blocks): b=64: 0.732 D, b=256: 0.860 D

### E3 interference of one new fact (dense relu D=1024, d=64; per seed the median over 8 new facts; reported: median (min-max) over 3 seeds)
| lam | N/D | rms Delta on stored facts | max |Delta| | novelty ||z_perp||^2/||z||^2 | rms Delta / (lam e_n/||z_perp||^2) (T4) | max SM-identity error | Spearman(|Delta|, |cos|) |
|---|---|---|---|---|---|---|---|
| 1e-06 | 0.25 | 9.1e-10 (8.3e-10-1.0e-09) | 3.2e-09 (2.8e-09-4.1e-09) | 1.1e-01 (9.7e-02-1.1e-01) | 5.0e-02 (5.0e-02-5.2e-02) | 9.5e-14 | 0.17 ± 0.04 |
| 1e-06 | 0.5 | 1.6e-09 (1.3e-09-2.5e-09) | 7.0e-09 (5.0e-09-9.1e-09) | 5.5e-02 (5.3e-02-5.9e-02) | 5.0e-02 (4.8e-02-5.1e-02) | 3.8e-13 | 0.11 ± 0.05 |
| 1e-06 | 0.75 | 6.9e-09 (5.8e-09-1.1e-08) | 2.8e-08 (2.0e-08-4.2e-08) | 2.4e-02 (2.2e-02-2.4e-02) | 6.5e-02 (6.1e-02-7.0e-02) | 1.8e-12 | 0.07 ± 0.01 |
| 1e-06 | 0.9 | 2.6e-08 (2.4e-08-5.8e-08) | 8.8e-08 (7.8e-08-2.0e-07) | 8.8e-03 (8.6e-03-9.1e-03) | 8.7e-02 (8.6e-02-9.3e-02) | 9.5e-12 | 0.03 ± 0.03 |
| 1e-06 | 0.99 | 3.8e-06 (1.9e-06-1.2e-05) | 1.2e-05 (6.5e-06-4.4e-05) | 7.5e-04 (5.5e-04-8.3e-04) | 2.5e-01 (2.1e-01-3.4e-01) | 1.6e-10 | 0.01 ± 0.02 |
| 1e-06 | 1.0 | 2.3e-02 (2.3e-02-2.7e-02) | 7.8e-02 (7.6e-02-9.0e-02) | 1.4e-30 (1.4e-30-1.5e-30) | saturated (novelty 0) | 6.2e-08 | 0.01 ± 0.01 |
| 1e-06 | 1.25 | 1.7e-02 (1.5e-02-1.8e-02) | 6.1e-02 (6.1e-02-7.1e-02) | 1.5e-30 (1.4e-30-1.7e-30) | saturated (novelty 0) | 6.5e-12 | 0.05 ± 0.01 |
| 1e-06 | 2.0 | 1.5e-02 (1.3e-02-1.5e-02) | 6.6e-02 (5.3e-02-6.7e-02) | 1.4e-30 (1.4e-30-1.6e-30) | saturated (novelty 0) | 2.7e-12 | 0.06 ± 0.01 |
| 0.001 | 0.25 | 9.1e-07 (8.3e-07-1.0e-06) | 3.2e-06 (2.8e-06-4.1e-06) | 1.1e-01 (9.7e-02-1.1e-01) | 5.0e-02 (5.0e-02-5.2e-02) | 7.5e-14 | 0.17 ± 0.04 |
| 0.001 | 0.5 | 1.6e-06 (1.3e-06-2.5e-06) | 7.0e-06 (5.0e-06-9.1e-06) | 5.5e-02 (5.3e-02-5.9e-02) | 5.0e-02 (4.8e-02-5.1e-02) | 4.3e-13 | 0.11 ± 0.05 |
| 0.001 | 0.75 | 6.9e-06 (5.8e-06-1.1e-05) | 2.8e-05 (2.0e-05-4.2e-05) | 2.4e-02 (2.2e-02-2.4e-02) | 6.5e-02 (6.1e-02-6.9e-02) | 1.7e-12 | 0.07 ± 0.01 |
| 0.001 | 0.9 | 2.6e-05 (2.4e-05-5.8e-05) | 8.7e-05 (7.8e-05-2.0e-04) | 8.8e-03 (8.6e-03-9.1e-03) | 8.7e-02 (8.6e-02-9.2e-02) | 7.4e-12 | 0.03 ± 0.03 |
| 0.001 | 0.99 | 3.1e-03 (1.4e-03-7.4e-03) | 1.0e-02 (5.3e-03-2.6e-02) | 7.5e-04 (5.5e-04-8.3e-04) | 1.9e-01 (1.7e-01-2.3e-01) | 7.3e-11 | 0.01 ± 0.02 |
| 0.001 | 1.0 | 8.0e-03 (2.4e-03-2.4e-02) | 3.0e-02 (8.9e-03-8.6e-02) | 1.4e-30 (1.4e-30-1.5e-30) | saturated (novelty 0) | 1.4e-10 | 0.02 ± 0.02 |
| 0.001 | 1.25 | 1.7e-02 (1.5e-02-1.8e-02) | 6.1e-02 (6.1e-02-7.1e-02) | 1.5e-30 (1.4e-30-1.7e-30) | saturated (novelty 0) | 5.9e-12 | 0.05 ± 0.01 |
| 0.001 | 2.0 | 1.5e-02 (1.3e-02-1.5e-02) | 6.6e-02 (5.3e-02-6.7e-02) | 1.4e-30 (1.4e-30-1.6e-30) | saturated (novelty 0) | 1.9e-12 | 0.06 ± 0.01 |
| 0.1 | 0.25 | 9.1e-05 (8.2e-05-1.0e-04) | 3.2e-04 (2.8e-04-4.0e-04) | 1.1e-01 (9.7e-02-1.1e-01) | 5.0e-02 (4.9e-02-5.2e-02) | 7.9e-14 | 0.17 ± 0.05 |
| 0.1 | 0.5 | 1.6e-04 (1.3e-04-2.4e-04) | 7.0e-04 (5.0e-04-9.0e-04) | 5.5e-02 (5.3e-02-5.9e-02) | 4.9e-02 (4.7e-02-5.0e-02) | 3.8e-13 | 0.11 ± 0.05 |
| 0.1 | 0.75 | 6.4e-04 (5.6e-04-1.0e-03) | 2.7e-03 (1.9e-03-3.9e-03) | 2.4e-02 (2.2e-02-2.4e-02) | 6.1e-02 (5.8e-02-6.6e-02) | 1.9e-12 | 0.07 ± 0.01 |
| 0.1 | 0.9 | 1.8e-03 (1.6e-03-4.4e-03) | 6.0e-03 (5.4e-03-1.5e-02) | 8.8e-03 (8.6e-03-9.1e-03) | 7.2e-02 (6.9e-02-7.4e-02) | 4.9e-12 | 0.04 ± 0.02 |
| 0.1 | 0.99 | 1.1e-02 (9.8e-03-2.0e-02) | 3.8e-02 (3.3e-02-6.9e-02) | 7.5e-04 (5.5e-04-8.3e-04) | 2.1e-02 (1.0e-02-2.2e-02) | 9.1e-12 | 0.02 ± 0.03 |
| 0.1 | 1.0 | 1.4e-02 (1.2e-02-1.7e-02) | 5.0e-02 (4.8e-02-5.8e-02) | 1.4e-30 (1.4e-30-1.5e-30) | saturated (novelty 0) | 9.9e-12 | 0.02 ± 0.03 |
| 0.1 | 1.25 | 1.7e-02 (1.5e-02-1.7e-02) | 6.0e-02 (6.0e-02-6.7e-02) | 1.5e-30 (1.4e-30-1.7e-30) | saturated (novelty 0) | 3.7e-12 | 0.05 ± 0.01 |
| 0.1 | 2.0 | 1.5e-02 (1.3e-02-1.5e-02) | 6.6e-02 (5.3e-02-6.7e-02) | 1.4e-30 (1.4e-30-1.6e-30) | saturated (novelty 0) | 1.2e-12 | 0.07 ± 0.01 |

Routed (D=1024, B=16, b=64, N=0.75D): fraction of stored facts in other blocks 0.937; bit-identical in ALL 24 trials: True; same-block rms Delta 4.31e-07.
WTA k=16 of D=1024 (exact sparse LU, N=0.5D, lam=1e-3): stored facts with support disjoint from the new key 0.445; of those, exactly unchanged 0.000; rms Delta disjoint 4.27e-06 vs overlapping 5.61e-06; Spearman(|Delta|, overlap) 0.15.

### E4/E5 stream `comp` (seeds [0, 1, 2]; tuned on seed 99: rff scale 1.0, lam 0.01; MLP lr 0.001, 100 Adam steps/task)
Score = R^2 (comp) or accuracy (cigauss, digits); `held-out` = 20 never-trained combinations (comp only); `learning acc` = score right after a task's own training (n/a for D >= 16k: checkpoint evaluation only); `forgetting max` = max over tasks of (best earlier score - final score).
| config | n | final mean score (trained tasks) | final min | held-out (unseen combos) | learning acc | forgetting max | persistent bytes | stored samples | wall s |
|---|---|---|---|---|---|---|---|---|---|
| rff-D256 | 3 | 0.693 ± 0.028 | 0.223 ± 0.554 | 0.592 ± 0.091 | 0.690 ± 0.038 | 0.119 ± 0.016 | 267264 | 0 | 10 |
| rff-D1024 | 3 | 0.859 ± 0.007 | 0.676 ± 0.137 | 0.813 ± 0.043 | 0.838 ± 0.007 | 0.018 ± 0.003 | 921600 | 6400 | 231 |
| rff-D4096 | 3 | 0.892 ± 0.007 | 0.768 ± 0.066 | 0.864 ± 0.042 | 0.866 ± 0.009 | 0.016 ± 0.025 | 921600 | 6400 | 333 |
| rff-D16384 | 3 | 0.909 ± 0.004 | 0.803 ± 0.055 | 0.892 ± 0.041 | n/a | 0.004 ± 0.008 | 921600 | 6400 | 252 |
| rff-D65536 | 3 | 0.916 ± 0.004 | 0.823 ± 0.071 | 0.902 ± 0.039 | n/a | 0.003 ± 0.011 | 921600 | 6400 | 544 |
| rbf-Dinf | 3 | 0.918 ± 0.005 | 0.829 ± 0.065 | 0.905 ± 0.036 | 0.884 ± 0.009 | 0.004 ± 0.005 | 921600 | 6400 | 251 |
| tpr-dx128-lam0.01 | 3 | 0.892 ± 0.014 | 0.780 ± 0.055 | 0.881 ± 0.046 | 0.840 ± 0.017 | 0.011 ± 0.008 | 921600 | 6400 | 285 |
| tpr-dx128-lam0.001 | 3 | 0.888 ± 0.016 | 0.766 ± 0.035 | 0.876 ± 0.044 | 0.787 ± 0.027 | 0.010 ± 0.005 | 921600 | 6400 | 259 |
| tpr-dx512-lam0.01 | 3 | 0.928 ± 0.004 | 0.844 ± 0.089 | 0.918 ± 0.035 | 0.888 ± 0.001 | 0.013 ± 0.017 | 921600 | 6400 | 271 |
| tpr-dx512-lam0.001 | 3 | 0.894 ± 0.008 | 0.758 ± 0.072 | 0.875 ± 0.047 | 0.833 ± 0.006 | 0.025 ± 0.027 | 921600 | 6400 | 255 |
| routed-B16-b256 | 3 | 0.670 ± 0.039 | 0.189 ± 0.483 | 0.560 ± 0.089 | 0.495 ± 0.066 | 0.044 ± 0.056 | 8454144 | 0 | 9 |
| routed-B64-b256 | 3 | 0.449 ± 0.043 | -0.580 ± 1.021 | 0.247 ± 0.172 | 0.214 ± 0.124 | 0.062 ± 0.075 | 33816576 | 0 | 11 |
| routed-B256-b256 | 3 | 0.135 ± 0.035 | -1.000 ± 0.000 | -0.109 ± 0.377 | -0.056 ± 0.075 | 0.335 ± 0.591 | 135266304 | 0 | 13 |
| arrow-B64-b256-g1024 | 3 | 0.803 ± 0.015 | 0.412 ± 0.318 | 0.752 ± 0.069 | 0.730 ± 0.012 | 0.047 ± 0.033 | 176439296 | 0 | 958 |
| rff-D4096-exact | 3 | 0.892 ± 0.005 | 0.763 ± 0.089 | 0.867 ± 0.039 | 0.866 ± 0.008 | 0.017 ± 0.034 | 134283264 | 0 | 217 |
| rff-D4096-fd64 | 3 | 0.400 ± 0.019 | 0.185 ± 0.085 | 0.277 ± 0.054 | 0.450 ± 0.026 | 0.514 ± 0.048 | 2162688 | 0 | 25 |
| rff-D4096-fd256 | 3 | 0.854 ± 0.005 | 0.695 ± 0.041 | 0.840 ± 0.058 | 0.842 ± 0.011 | 0.015 ± 0.010 | 8454144 | 0 | 56 |
| rff-D4096-fd1024 | 3 | 0.883 ± 0.004 | 0.743 ± 0.086 | 0.862 ± 0.039 | 0.863 ± 0.009 | 0.020 ± 0.045 | 33619968 | 0 | 296 |
| mlp-replay-full | 3 | 0.898 ± 0.006 | 0.713 ± 0.155 | 0.851 ± 0.065 | 0.864 ± 0.004 | 0.021 ± 0.009 | 1309704 | 6400 | 355 |
| mlp-replay-tight10pct | 3 | 0.864 ± 0.006 | 0.673 ± 0.099 | 0.826 ± 0.085 | 0.855 ± 0.005 | 0.061 ± 0.015 | 893976 | 640 | 364 |

### E4/E5 stream `cigauss` (seeds [0, 1, 2]; tuned on seed 99: rff scale 0.5, lam 0.001; relu lam 10.0; MLP lr 0.001, 100 Adam steps/task)
Score = R^2 (comp) or accuracy (cigauss, digits); `held-out` = 20 never-trained combinations (comp only); `learning acc` = score right after a task's own training (n/a for D >= 16k: checkpoint evaluation only); `forgetting max` = max over tasks of (best earlier score - final score).
| config | n | final mean score (trained tasks) | final min | held-out (unseen combos) | learning acc | forgetting max | persistent bytes | stored samples | wall s |
|---|---|---|---|---|---|---|---|---|---|
| rff-D256 | 3 | 0.940 ± 0.014 | 0.770 ± 0.066 | n/a | 0.976 ± 0.003 | 0.163 ± 0.127 | 467968 | 0 | 2 |
| rff-D1024 | 3 | 0.996 ± 0.003 | 0.953 ± 0.076 | n/a | 0.998 ± 0.003 | 0.030 ± 0.025 | 3168000 | 3000 | 17 |
| rff-D4096 | 3 | 0.998 ± 0.003 | 0.967 ± 0.080 | n/a | 0.999 ± 0.003 | 0.013 ± 0.014 | 3168000 | 3000 | 28 |
| rff-D16384 | 3 | 0.999 ± 0.003 | 0.983 ± 0.052 | n/a | n/a | 0.007 ± 0.014 | 3168000 | 3000 | 39 |
| rff-D65536 | 3 | 0.999 ± 0.001 | 0.983 ± 0.029 | n/a | n/a | 0.010 ± 0.000 | 3168000 | 3000 | 135 |
| relu-D4096 | 3 | 0.999 ± 0.002 | 0.977 ± 0.038 | n/a | 0.999 ± 0.001 | 0.013 ± 0.014 | 3168000 | 3000 | 25 |
| rbf-Dinf | 3 | 0.999 ± 0.002 | 0.977 ± 0.057 | n/a | 0.999 ± 0.001 | 0.010 ± 0.000 | 3168000 | 3000 | 42 |
| routed-B16-b256 | 3 | 0.776 ± 0.059 | 0.613 ± 0.087 | n/a | 0.801 ± 0.049 | 0.110 ± 0.050 | 11665408 | 0 | 19 |
| routed-B64-b256 | 3 | 0.652 ± 0.019 | 0.433 ± 0.123 | n/a | 0.670 ± 0.024 | 0.200 ± 0.099 | 46661632 | 0 | 32 |
| routed-B256-b256 | 3 | 0.506 ± 0.041 | 0.323 ± 0.080 | n/a | 0.521 ± 0.034 | 0.320 ± 0.286 | 186646528 | 0 | 40 |
| arrow-B64-b256-g1024 | 3 | 0.736 ± 0.039 | 0.557 ± 0.014 | n/a | 0.793 ± 0.022 | 0.257 ± 0.063 | 190087168 | 0 | 945 |
| rff-D4096-exact | 3 | 0.999 ± 0.002 | 0.973 ± 0.072 | n/a | 0.999 ± 0.002 | 0.010 ± 0.000 | 137494528 | 0 | 139 |
| rff-D4096-fd64 | 3 | 0.874 ± 0.028 | 0.680 ± 0.090 | n/a | 0.940 ± 0.018 | 0.267 ± 0.141 | 5373952 | 0 | 15 |
| rff-D4096-fd256 | 3 | 0.979 ± 0.014 | 0.833 ± 0.057 | n/a | 0.993 ± 0.009 | 0.117 ± 0.137 | 11665408 | 0 | 37 |
| rff-D4096-fd1024 | 3 | 0.998 ± 0.003 | 0.960 ± 0.108 | n/a | 0.999 ± 0.003 | 0.013 ± 0.014 | 36831232 | 0 | 183 |
| mlp-replay-full | 3 | 0.948 ± 0.009 | 0.813 ± 0.072 | n/a | 0.997 ± 0.001 | 0.173 ± 0.080 | 1596204 | 3000 | 120 |
| mlp-replay-tight10pct | 3 | 0.539 ± 0.133 | 0.190 ± 0.228 | n/a | 0.998 ± 0.001 | 0.807 ± 0.217 | 1238880 | 300 | 77 |

### E4/E5 stream `digits` (seeds [0, 1, 2]; tuned on seed 99: rff scale 2.0, lam 0.001; relu lam 1.0; MLP lr 0.003, 100 Adam steps/task)
Score = R^2 (comp) or accuracy (cigauss, digits); `held-out` = 20 never-trained combinations (comp only); `learning acc` = score right after a task's own training (n/a for D >= 16k: checkpoint evaluation only); `forgetting max` = max over tasks of (best earlier score - final score).
| config | n | final mean score (trained tasks) | final min | held-out (unseen combos) | learning acc | forgetting max | persistent bytes | stored samples | wall s |
|---|---|---|---|---|---|---|---|---|---|
| rff-D256 | 3 | 0.979 ± 0.010 | 0.931 ± 0.036 | n/a | 0.984 ± 0.005 | 0.015 ± 0.013 | 283648 | 0 | 2 |
| rff-D1024 | 3 | 0.989 ± 0.010 | 0.962 ± 0.023 | n/a | 0.991 ± 0.007 | 0.006 ± 0.013 | 745328 | 1259 | 2 |
| rff-D4096 | 3 | 0.989 ± 0.000 | 0.962 ± 0.023 | n/a | 0.992 ± 0.005 | 0.012 ± 0.013 | 745328 | 1259 | 4 |
| rff-D16384 | 3 | 0.990 ± 0.005 | 0.962 ± 0.047 | n/a | n/a | 0.006 ± 0.013 | 745328 | 1259 | 15 |
| rff-D65536 | 3 | 0.991 ± 0.007 | 0.969 ± 0.049 | n/a | n/a | 0.006 ± 0.013 | 745328 | 1259 | 58 |
| relu-D4096 | 3 | 0.991 ± 0.005 | 0.969 ± 0.014 | n/a | 0.993 ± 0.003 | 0.006 ± 0.013 | 745328 | 1259 | 4 |
| rbf-Dinf | 3 | 0.991 ± 0.007 | 0.969 ± 0.049 | n/a | 0.993 ± 0.007 | 0.006 ± 0.013 | 745328 | 1259 | 3 |
| routed-B16-b256 | 3 | 0.959 ± 0.017 | 0.884 ± 0.014 | n/a | 0.964 ± 0.011 | 0.015 ± 0.013 | 8716288 | 0 | 2 |
| routed-B64-b256 | 3 | 0.937 ± 0.039 | 0.881 ± 0.075 | n/a | 0.952 ± 0.035 | 0.034 ± 0.013 | 34865152 | 0 | 3 |
| routed-B256-b256 | 3 | 0.921 ± 0.050 | 0.840 ± 0.185 | n/a | 0.930 ± 0.058 | 0.022 ± 0.027 | 139460608 | 0 | 14 |
| arrow-B64-b256-g1024 | 3 | 0.971 ± 0.012 | 0.925 ± 0.070 | n/a | 0.977 ± 0.023 | 0.022 ± 0.035 | 177553408 | 0 | 334 |
| rff-D4096-exact | 3 | 0.991 ± 0.005 | 0.969 ± 0.027 | n/a | 0.993 ± 0.007 | 0.006 ± 0.013 | 134545408 | 0 | 48 |
| rff-D4096-fd64 | 3 | 0.972 ± 0.019 | 0.899 ± 0.095 | n/a | 0.977 ± 0.020 | 0.015 ± 0.013 | 2424832 | 0 | 19 |
| rff-D4096-fd256 | 3 | 0.989 ± 0.009 | 0.959 ± 0.036 | n/a | 0.991 ± 0.007 | 0.006 ± 0.013 | 8716288 | 0 | 40 |
| rff-D4096-fd1024 | 3 | 0.991 ± 0.005 | 0.969 ± 0.027 | n/a | 0.993 ± 0.007 | 0.006 ± 0.013 | 33882112 | 0 | 79 |
| mlp-replay-full | 3 | 0.930 ± 0.018 | 0.855 ± 0.093 | n/a | 0.989 ± 0.012 | 0.145 ± 0.093 | 1348144 | 1259 | 25 |
| mlp-replay-tight10pct | 3 | 0.868 ± 0.066 | 0.738 ± 0.223 | n/a | 0.991 ± 0.009 | 0.262 ± 0.223 | 1052524 | 125 | 19 |

### E4 paired differences (comp stream, same stream seeds; mean ± 95% CI half-width; n = #common seeds)
| A - B | n | held-out R^2 diff | final trained R^2 diff |
|---|---|---|---|
| rff-D65536 - rff-D4096 | 3 | 0.0371 ± 0.0044 | 0.0236 ± 0.0035 |
| rff-D16384 - rff-D4096 | 3 | 0.0277 ± 0.0038 | 0.0169 ± 0.0038 |
| rbf-Dinf - rff-D65536 | 3 | 0.0036 ± 0.0028 | 0.0024 ± 0.0010 |
| tpr-dx512-lam0.01 - rbf-Dinf | 3 | 0.0133 ± 0.0009 | 0.0093 ± 0.0020 |
| tpr-dx512-lam0.01 - rff-D4096 | 3 | 0.0540 ± 0.0075 | 0.0354 ± 0.0048 |
| rbf-Dinf - mlp-replay-full | 3 | 0.0545 ± 0.0294 | 0.0204 ± 0.0026 |
| tpr-dx512-lam0.01 - mlp-replay-full | 3 | 0.0678 ± 0.0302 | 0.0298 ± 0.0025 |
| rff-D4096 - mlp-replay-full | 3 | 0.0138 ± 0.0251 | -0.0057 ± 0.0063 |
| arrow-B64-b256-g1024 - rff-D1024 | 3 | -0.0609 ± 0.0269 | -0.0566 ± 0.0105 |
| routed-B64-b256 - rff-D16384 | 3 | -0.6450 ± 0.1529 | -0.4599 ± 0.0456 |

### E4 post-hoc fairness check: lam sweep for routed blocks (tuning seed 99, b = 256)
| stream | B | lam=0.001 | lam=0.01 | lam=0.1 | lam=1 | lam=10 | lam=100 |
|---|---|---|---|---|---|---|---|
| comp | 16 | 0.609 / 0.535 | 0.675 / 0.624 | 0.607 / 0.569 | 0.399 / 0.362 | 0.115 / 0.092 | -0.098 / -0.067 |
| comp | 64 | 0.363 / 0.227 | 0.449 / 0.331 | 0.409 / 0.331 | 0.249 / 0.197 | -0.002 / 0.007 | -0.125 / -0.082 |
| cigauss | 16 | 0.783 | 0.793 | 0.743 | 0.619 | 0.403 | 0.128 |
| cigauss | 64 | 0.660 | 0.666 | 0.656 | 0.529 | 0.256 | 0.129 |
(comp: final trained R^2 / held-out R^2; cigauss: accuracy)

### E6 persistence (fresh process; numpy 2.5.4, threads 2)
| learner | state file bytes | reload bit-identical | resume (5 more tasks) bit-identical | batch vs single-row bit-identical | max |batch - single| |
|---|---|---|---|---|---|
| dense_relu1024 | 8405302 | True | True | False | 2.3e-14 |
| hybrid_dual_rff16384 | 92567 | True | True | False | 3.8e-15 |
| hybrid_primal_rff2048 | 33587460 | True | True | False | 6.8e-15 |
| kernel_inf | 92519 | True | True | False | 8.2e-12 |
| routed_B64_b256 | 33817587 | True | True | False | 8.9e-16 |
| arrow_B16_b128_g256 | 6853402 | True | True | False | 2.8e-15 |
| wta_cg_D16384_k32 | 5064025 | True | True | False | 4.4e-16 |
| fd_D2048_ell256 | 4227421 | True | True | False | 2.4e-15 |
| mlp_replay | 1054519 | True | True | False | 6.0e-07 |

### E9 structural retention (routed D = 65,536, 3 seeds)
- A: 2561 protected facts in 32 blocks, 1000000 new facts streamed (125114 rejected), 256100 bit-comparisons, mismatches 0, checksum mismatches 0, single-query bit-identical True, batch-vs-single identical False, rule-of-three bound 1.2e-05
- A: 2519 protected facts in 32 blocks, 1000000 new facts streamed (124750 rejected), 251900 bit-comparisons, mismatches 0, checksum mismatches 0, single-query bit-identical True, batch-vs-single identical False, rule-of-three bound 1.2e-05
- A: 2529 protected facts in 32 blocks, 1000000 new facts streamed (124834 rejected), 252900 bit-comparisons, mismatches 0, checksum mismatches 0, single-query bit-identical True, batch-vs-single identical False, rule-of-three bound 1.2e-05
- B: 0.757 of old facts in untouched cells, all bit-identical True; touched cells: 1.000 changed, rms change 2.35e-04, rms retrieval error of old facts in touched cells 6.10e-05 -> 2.63e-04
- B: 0.747 of old facts in untouched cells, all bit-identical True; touched cells: 1.000 changed, rms change 2.10e-04, rms retrieval error of old facts in touched cells 6.18e-05 -> 2.40e-04
- B: 0.751 of old facts in untouched cells, all bit-identical True; touched cells: 1.000 changed, rms change 1.84e-04, rms retrieval error of old facts in touched cells 5.93e-05 -> 2.13e-04

### Reading of the results (each bullet [EMP-ours] unless tagged)

**E0 exactness.** Every exact variant reproduces joint ridge on all data to <= 4.9e-11 absolute (<= 1.2e-11 relative;
the CG variant is the loosest, by its tolerance) and is order/chunk invariant to <= 1.3e-11.

**E2 capacity / saturation (random facts, d = 64).**
- Dense exact memories store exactly D facts: with lam = 1e-6 every fact is retrieved to e <= 1e-10 up to N = 0.9 D
  and to e <= 4e-4 at N = D for D = 256, 1,024, 4,096 (max e at N = D/2 is 1e-13). Past D the mean error follows the least-squares law (1 - D/N)
  within the seed CI at every checkpoint (D = 4,096: 0.0913 ± 0.0085 at 1.1 D vs 0.0908 predicted; 0.506 ± 0.027 at 2 D
  vs 0.500), and the per-fact eps = 1e-2 retention collapses exactly as T3(b) predicts (0.267 ± 0.017 vs 0.260 at
  1.1 D). Saturation is graceful in the mean and catastrophic per fact.
- Larger lam trades capacity for conditioning: eps-capacity 1.0 D (lam = 1e-6), 0.9 D (1e-3), 0.5-0.9 D (0.1).
- Routed blocks follow the balls-in-bins law to three decimals (D = 65,536, b = 64: mean e 0.0504 ± 0.0012 at N = D vs
  0.050 predicted; b = 256: 0.0251 ± 0.0024 vs 0.025). Their eps-capacity (99% of facts) is 0.75 D for b = 64 and
  between 0.75 and 0.9 D for b = 256 (predicted 0.73 D / 0.86 D), constant from D = 1,024 to D = 65,536 at grid
  resolution except two configurations (b = 64 at D = 16,384: 0.5 D, one seed kept 98.6% at 0.75 D; b = 256 at
  D = 1,024: 0.9 D), i.e. capacity grows linearly in D with persistent bytes linear in D (8 D (b+1)/2). Past saturation the damage is local: at 1.1 D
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
  26-344 x Var(y) at N = D (no error correction, non-zero-mean features); the SDM-like WTA Hebbian readout returns ~Var(y)
  (0.94); Frequent Directions has eps-capacity exactly ell (ell = 512 of D = 1,024: 0.5 D) and degrades past it.

**E3 interference.** The Sherman-Morrison identity holds to <= 6e-8 (worst case at N = D, lam = 1e-6, near-singular
A; <= 1.6e-10 elsewhere). Below capacity the rms change of stored facts caused by one new fact scales linearly in lam
(9e-10 at lam = 1e-6, 9e-7 at 1e-3, 9e-5 at 0.1, N = D/4), i.e. exactly the O(lam / ||z_perp||^2) null-space law of
T4(iii); as N -> D the novelty ||z_perp||^2/||z||^2 falls (0.11 at N = D/4 -> 7.5e-4 at 0.99 D; far below the isotropic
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
learner: the same input predicted alone vs inside a batch differs by up to 2.3e-14 (float64; 8.2e-12 for the exact kernel learner) / 6e-7
(fp32 MLP).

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
  global block (arrowhead, g = 1,024) recovers most of it (0.75 held-out, 3 seeds) but stays below dense D = 1k
  (0.81; paired -0.061 ± 0.027).
  P11 confirmed in sign, far larger in size than expected.

**E5 class-incremental (single head, no task ids).** Gaussian 50-task / 100-class stream: every exact dense learner
with D >= 1k reaches 0.996-0.999 final accuracy (forgetting_max <= 0.03); D = 256 0.940. MLP + full replay 0.948
(forgetting_max 0.17), with a 10% buffer 0.54 (forgetting_max 0.81). Split digits: exact D >= 1k 0.989-0.991, MLP +
full replay 0.930 (forgetting_max 0.145), 10% buffer 0.868. Routed blocks lose 3-7 points on digits (0.92-0.96) and
22-49 points on the Gaussian stream (0.51-0.78); the arrowhead recovers digits to 0.971 but not the Gaussian stream
(0.74, 3 seeds). Both streams are near ceiling for dense exact learners, so they cannot discriminate D >= 1k.

**E7 sketches on structured streams.** Frequent Directions (exact cross-moment, shifted solve) on D = 4,096 RFF
features, 3 seeds: ell = 1,024 (34-37 MB) is within 0.01 of the exact primal (134-137 MB) on all three streams (digits
0.991 vs 0.991, Gaussian CI 0.998 vs 0.999, comp held-out 0.862 vs 0.867); ell = 256 (8.5-11.7 MB) costs 0.003 / 0.019 /
0.027; ell = 64 costs 0.019 / 0.124 and collapses on comp (held-out 0.28). Sketches are useful exactly where the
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
| F10 | bitwise determinism is path-dependent | any learner, any BLAS | same input in a batch vs alone differs by up to 2.3e-14 (8.2e-12 for the exact kernel learner, 6e-7 for fp32 MLP); caches rebuilt with a different GEMM blocking differ in the last bits | measured (E6); fixed for the dual by replaying the original blocking |
| F11 | joint-equivalence is not retention | contradictory or over-capacity streams | old-task scores move with the joint optimum (forgetting_max > 0 in E2/E4/E5) | by T1 |
| F12 | only quadratic objectives are exactly accumulable | classification by one-hot least squares | no calibrated probabilities; class-imbalance handled only through targets | scope limit |
| F13 | large dense statistics crash the BLAS | one float64 matrix >= 2^31 bytes (D = 16,384) on this numpy 2.5.4 / scipy-openblas 0.3.34 build | segfault inside `Z.T @ Z` (K = 1,024) and inside LAPACK `potrf`; D = 12,288 (1.2 GB) runs | measured (E1; the segfault is in `logs/queue.log`, the D = 12,288 run and the 2e-11 agreement are not recorded in `results/` or `logs/`); worked around by 4,096-blocked accumulation, Cholesky and triangular solves (`blocked_cholesky_solve`, agrees with LAPACK to 2e-11) |
| F14 | fragmentation without a shared component | routed blocks on generalisation / class-incremental streams | comp held-out R^2 0.56 / 0.25 / -0.11 for B = 16 / 64 / 256 (3 seeds); Gaussian CI accuracy 0.51-0.78 vs 0.999 | measured (E4/E5); not a lam artefact (sweep) |

## 6. Falsifiable predictions and their status

Registered in `proto/*.py` docstrings / T-sections before the corresponding run unless marked *post hoc*.

| # | prediction | test | outcome |
|---|---|---|---|
| P1 | dense exact, lam -> 0: mean retrieval error = (1 - D/N)_+ | E2 | **confirmed** at every checkpoint, D = 256-4,096 (e.g. 0.0913 ± 0.0085 vs 0.0908 at 1.1 D) |
| P2 | per-fact eps = 1e-2 retention past D = P(\|g\| <= sqrt(eps N/(N-D))) | E2 | **confirmed** for D = 1,024-4,096 (0.258-0.267 vs 0.260 at 1.1 D; 0.113-0.114 vs 0.112 at 2 D); D = 256 is noisier (0.32 ± 0.32 vs 0.263 at 1.1 D) |
| P3 | routed mean error = balls-in-bins sum E(n_j - b)_+ / N | E2 | **confirmed** to 3 decimals (D = 65,536) |
| P4 | routed eps-capacity 0.73 D (b = 64), 0.86 D (b = 256), independent of D | E2 | **consistent** at grid resolution (0.75 D pass / 0.9 D fail for both b), D = 1k-65k, in 6 of 8 configurations; exceptions: b = 64 at D = 16,384 fails at 0.75 D (one seed 98.6%), b = 256 at D = 1,024 passes 0.9 D |
| P5 | below capacity, interference ~ lam / \|\|z_perp\|\|^2; at N >= D it is O(1) | E3 | **confirmed**: rms Delta proportional to lam over 5 decades; jumps to ~1e-2 at N = D |
| P6 | routed: facts in other blocks bit-identical after any update | E3, E9 | **confirmed** (24/24 trials; 0 mismatches over 10^6 streamed facts) |
| P7 | disjoint sparse supports still interfere in exact ridge | E3 | **confirmed** (0% of disjoint-support facts unchanged) |
| P8 | FD eps-capacity on random facts = ell | E2 | **confirmed** (ell = 512 of D = 1,024 passes at 0.5 D, fails at 0.75 D) |
| P9 | nnz(S)/D^2 for random-threshold WTA codes -> 1 as N grows | E8 | **not reached** for N <= 10^5: growth is sub-uniform (0.035 vs 0.091 predicted at D = 16k, k = 16, N = 10^5); asymptote open |
| P10 | unseen-combination R^2 saturates by D ~ 4,096 (D = 65,536 within CI of D = 4,096) | E4 | **falsified**: +0.037 ± 0.004 from 4k to 65k; saturation only at the kernel limit (65k vs inf: +0.004 ± 0.003) |
| P11 | routed blocks generalise worse than dense of equal D; arrowhead recovers most of it | E4, E5 | **first half confirmed, far stronger than expected** (comp held-out 0.56 / 0.25 / -0.11 for B = 16 / 64 / 256, 3 seeds; not a lam artefact); **second half on digits** (0.971 vs 0.991) **and comp** (arrowhead held-out 0.75 vs routed B = 64 0.25 and dense D = 1k 0.81), not on the Gaussian CI stream (0.74) |
| P12 *post hoc* | smaller k at fixed D lowers capacity (rank limited by rarely-winning units) | E2-wta | observed; needs a registered retest with balanced (fixed-rate) winners |
| P14 *post hoc* | low-dimensional keys (d = 8) lower the eps-capacity at fixed lam (worse conditioning) | E2-d8 | observed: 0-0.25 D vs 0.5-0.9 D at lam = 0.1; unchanged (0.9-1.0 D) at lam <= 1e-3 |
| P13 *post hoc* | a tensor-product (descriptor (x) input) feature map beats unstructured random features of any D, including D = infinity | E4 | **observed** (+0.0133 ± 0.0009 held-out vs D = inf); needs a registered rerun on new streams |

Open challenges to the theory (each would falsify a T-statement): an exactly joint-equivalent learner over dense
random features with o(D^2) state when N >> D^2 (T2); a fixed-feature linear readout storing more than D generic
real-valued facts exactly (T3); a routed-block update that changes a prediction in an untouched block on the same
build and query path (T7).

## 7. Resource table (per learner; d = input dim, m = outputs, N = samples seen)

| learner | persistent bytes | trainable params | fixed (seeded, not stored) params | active FLOPs / query | update FLOPs / sample | solve |
|---|---|---|---|---|---|---|
| DenseExact D | 8(D(D+1)/2 + Dm) packed (8(D^2+Dm) as stored) | Dm | dD | 2dD + 2Dm | 2D^2 | D^3/3 |
| HybridExact D (dual phase) | 8N(d+m) (raw data) | Dm | dD | 2dD + 2Dm | 2ND (Gram row) + N^2 (Cholesky append, amortised) | N^2 m + NDm |
| HybridExact D (primal phase) | as DenseExact | Dm | dD | 2dD + 2Dm | 2D^2 | D^3/3 |
| KernelExact (D = inf) | 8N(d+m) | N m (dual coefficients) | 0 | 2N(d+m) | O(N d + N^2) | N^2 m |
| Routed B x b (D = Bb) | 8B(b(b+1)/2 + bm) packed | Dm (active: bm) | d(b + bits) | 2d(bits+b) + 2bm | 2b^2 | b^3/3 per dirty block |
| Arrowhead (+g) | + 8(g(g+1)/2 + gm + Bbg) | (D+g)m (active (b+g)m) | d(b+g+bits) | 2d(bits+b+g) + 2(b+g)m | 2(b^2+bg+g^2) | B(b^3/3+b^2 g+bg^2) + g^3/3 |
| SparseWTA D, k | 12 nnz(S) + 16Dm | Dm (active km) | dD | 2dD + 2km | ~k^2 (sparse add) | CG: iters x nnz |
| FD sketch ell | 8(ell D + Dm) | Dm | dD | 2dD + 2Dm | O(ell D) amortised | ell^2 D |
| MLP + replay | 12 P + 4 cap (d+m) | P | 0 | 2P | iters x 2 x 3P x (batch+64) | - |

Concrete sizes at D = 65,536, m = 10, b = 256, g = 1,024 (E1): dense 34.4 GB (17.2 GB packed) -- not runnable under the
16 GB cap; routed 0.14 GB; arrowhead 0.68 GB; FD ell = 1,024 0.54 GB; dual with N = 10^5 inputs of d = 64: 0.06 GB.

## 8. What H1 recommends carrying forward (and what not)

1. **Do not pursue "dense high-D random features + exact ridge" as a fixed-size memory.** Its exact state is
   Theta(min(N d, D^2)) (T2); at D = 65,536 the primal statistic alone is 34 GB. Below that, it is a replay buffer
   with a closed-form solver (the dual), which is fine but not a new memory principle.
2. **Exact analytic memory is worth keeping as a *component*,** in the storage-optimal hybrid form (raw data while
   cheaper, statistic afterwards), wherever the target is a quadratic objective over fixed or slowly-frozen features:
   it is order/boundary-free, joint-optimal, bit-reproducible across restarts (E6), O(D^2) or O(b^2) per update
   independent of history length.
3. **For protection, use structured co-activation:** a fixed router + independent exact blocks (+ optional shared
   global block). It is the only mechanism in this study with a "forgetting impossible" guarantee (bit-exact, T7, E9),
   its exact state is linear in D (D(b+1)/2), and capacity grows linearly with D (0.73-0.86 D predicted, 0.5-0.9 D on the E2 grid; 0.9 D with a global
   block). The price: (i) zero plasticity in protected cells, (ii) the router must be frozen (a learned router breaks
   exactness unless raw data are kept), (iii) fragmentation on generalisation tasks (E4/E5), (iv) a global block
   re-couples everything and loses the bitwise guarantee.
4. **Structure beats dimension for generalisation:** on the compositional stream, a tensor-product feature map that
   binds input features to the task descriptor (D ~ 4.6k) beats unstructured random features at every D tested,
   including the D = infinity kernel limit, and beats the trained MLP + full replay (+0.068 ± 0.030 held-out R^2, E4). D is an approximation parameter converging to a kernel limit (T8); the
   inductive bias of the feature map, not its size, decides unseen-combination generalisation.
5. **Report capacity in facts per persistent byte and per trainable parameter**, not in D: dense exact 16.4 kB/fact
   (D = 4,096, packed), routed ~1.2 kB/fact (b = 256, packed), raw replay 0.52 kB/fact for d = 64 facts. For pure memorisation an
   exact analytic memory is *less* storage-efficient than storing the facts.

## 9. Limitations and what H1 could not do this round

- CPU only, shared lane (~17 agents on 16 logical CPUs): every process got 20-45% of a core; the dense
  runs at D >= 16,384 (all three streams) therefore use checkpoint evaluation only (no per-task diagonal), and only one router family (orthogonal
  LSH) and one block size per generalisation run were tried.
- Inputs are synthetic (Gaussian facts, random-MLP compositional mechanisms, Gaussian class mixtures, sklearn digits);
  no learned embeddings (CAM keys) were used, so the effect of low intrinsic dimension of real keys on numerical
  rank (capacity << D) is only partially probed (E2 with d = 8 keys, completed for 3 seeds; P14).
- Not implemented: Nystrom / low-rank + diagonal, banded / chordal co-activation structures (T2 covers them only via
  the upper bound), hashed covariances (classified as approximate without a bound), learned routers.
- The storage lower bound (T2) is proven for V = Sym(D) or the full block-diagonal algebra of a fixed partition (inverse-closed,
  containing I; T2(b)); the general sparse-pattern case is open.
- Statistical retention claims stop at ~10^5-10^7 checks; 12-nines statements rest on the structural argument (T7),
  whose assumptions (deterministic floating point, canonical query path, no hardware faults) are not themselves tested
  beyond this machine and build.
- MLP + replay was given a single architecture (2 x 256, Adam) with a 4-point tuning grid; a stronger trained baseline
  might narrow or reverse gaps.

## 10. Citations (fetched and checked this round by an H1 sub-agent; arXiv/proceedings/Crossref pages)

| key | reference | used for | status |
|---|---|---|---|
| ghashami2016fd | M. Ghashami, E. Liberty, J. M. Phillips, D. P. Woodruff, "Frequent Directions: Simple and Deterministic Matrix Sketching", SIAM J. Computing 45(5):1762-1792, 2016, doi 10.1137/15M1009718, arXiv 1501.01711 | FD guarantee 0 <= A^T A - B^T B, \|\|A^T A - B^T B\|\|_2 <= \|\|A - A_k\|\|_F^2/(ell-k) (paper body Thm 1.1; the abstract states only the spectral bound) | verified |
| liberty2013fd | E. Liberty, "Simple and Deterministic Matrix Sketching", KDD 2013, doi 10.1145/2487575.2487623, arXiv 1206.0594 | FD algorithm | verified |
| rahimi2007rff | A. Rahimi, B. Recht, "Random Features for Large-Scale Kernel Machines", NIPS 2007 | RFF -> Gaussian kernel (T8) | verified |
| rudi2017rf | A. Rudi, L. Rosasco, "Generalization Properties of Learning with Random Features", NIPS 2017, arXiv 1602.04474 | O(sqrt(n) log n) features suffice for O(1/sqrt(n)) bounds (abstract) | verified |
| williams2000nystrom | C. K. I. Williams, M. Seeger, "Using the Nystrom Method to Speed Up Kernel Machines", NIPS 2000 | low-rank alternative (not run) | verified |
| zhuang2022acil | H. Zhuang, Z. Weng, H. Wei et al., "ACIL: Analytic Class-Incremental Learning with Absolute Memorization and Privacy Protection", NeurIPS 2022, arXiv 2205.14922 | prior analytic (recursive least squares) CIL | verified (bibliographic only) |
| mcdonnell2023ranpac | M. D. McDonnell, D. Gong, A. Parveneh et al., "RanPAC: Random Projections and Pre-trained Models for Continual Learning", NeurIPS 2023, arXiv 2307.02251 | random projection to M = 10,000 dims + analytic head (paper body Sec. 5) | verified |
| peng2023icl | L. Peng, P. V. Giampouras, R. Vidal, "The Ideal Continual Learner: An Agent That Never Forgets", ICML 2023, arXiv 2305.00316 | context | verified (bibliographic only) |
| lample2019pkm | G. Lample, A. Sablayrolles, M. Ranzato et al., "Large Memory Layers with Product Keys", NeurIPS 2019, arXiv 1907.05242 | sparse addressing context | verified (bibliographic only) |
| berges2025memory | V.-P. Berges, B. Oguz, D. Haziza et al., "Memory Layers at Scale", ICML 2025, PMLR 267:3831-3842, arXiv 2412.09764 | context | verified (bibliographic only) |
| zeng2019owm | G. Zeng, Y. Chen, B. Cui, S. Yu, "Continual learning of context-dependent processing in neural networks", Nature Machine Intelligence 1(8):364-372, 2019, doi 10.1038/s42256-019-0080-x | OWM (orthogonal weights modification); T4(iii) is its exact-ridge analogue | verified (bibliographic only) |
| kanerva1988sdm | P. Kanerva, "Sparse Distributed Memory", MIT Press, 1988 | SDM-like Hebbian baseline (DiagWTA) | verified (catalogue record) |
| dasgupta2017fly | S. Dasgupta, C. F. Stevens, S. Navlakha, "A neural algorithm for a fundamental computing problem", Science 358(6364):793-796, 2017 | sparse expansion + winner-take-all (WTA mechanism NOT confirmed from fetched pages: could not verify) | partially verified |
| cover1965 | T. M. Cover, "Geometrical and Statistical Properties of Systems of Linear Inequalities...", IEEE Trans. Electronic Computers EC-14(3):326-334, 1965 | capacity of linear threshold units: statement could not be verified from a fetched page; NOT used | could not verify the statement |

No other paper is cited; the directive's other items (Toy Models of Superposition, Superposition of Many Models,
HDC/VSA, TPR, Modern Hopfield, SAE, MDL, Titans/Hope) were not looked up by H1 this round (other teams' scope).

## Appendix: reproduce

```
cd research/continual_learning/proposals/H1/proto
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="taskset -c 48-55,96-103 /workspace/venvs/clr/bin/python"
$PY exp_exactness.py                                  # E0
$PY exp_storage.py formulas; $PY exp_storage.py span  # E1 formulas, span dimension
$PY exp_storage.py measure                            # E1 measured (needs ~6 GB RSS for dense D = 16,384)
for g in dense routed arrow wta approx; do $PY exp_capacity.py $g 0,1,2 64; done    # E2
$PY exp_capacity.py dense 0,1,2 8                     # E2, low-dimensional keys
$PY exp_interference.py                               # E3
for s in comp cigauss digits; do $PY exp_generalize.py $s tune; done                # seed-99 tuning
for s in comp cigauss digits; do for g in hybrid kernel routed sketch mlp; do $PY exp_generalize.py $s $g; done; done
$PY exp_generalize.py comp tpr                        # E4 structured (tensor-product) features
$PY persist_test.py                                   # E6 (spawns fresh processes)
$PY exp_storage.py nnz                                # E8
$PY exp_protect.py                                    # E9 (~15 min/seed on a shared core)
$PY analyze.py                                        # -> results/SUMMARY.md
```
`run_queue.sh` runs the whole list with 3 parallel slots. Every script writes JSON into `../results/` and is
deterministic given its seeds (generalisation runs are resumable per (seed, config)).
