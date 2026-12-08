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
0.73 D for b = 64 (Poisson loads), measured between 0.75 D and 0.9 D, and 0.75 D (E2 checkpoint grid).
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
the same input in a batch vs alone differ by up to 2e-14 for every learner, including MLPs -- so a protected query must
use a canonical evaluation path), and no memory/storage corruption (detected by per-block sha256 checksums).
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
is small, because ridge amplifies Gram errors by up to ~1/lam: relative prediction gap 0.025 (lam = 1) but 0.063
(lam = 0.01) at D = 262,144. Under the assumptions of [THM-src Rudi & Rosasco, NIPS 2017] O(sqrt(n) log n) random
features already give O(1/sqrt(n)) learning *rates*; that statement concerns rates, not constants, and our
pre-registered reading of it (P10: "saturation by D ~ 4k at n = 6,400") was falsified in E4 -- the small tuned lam
(0.01) keeps finite-D RFF measurably below the kernel limit until D ~ 65k.
