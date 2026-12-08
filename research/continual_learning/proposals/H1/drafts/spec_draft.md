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
| H1.e | practical at 4k/16k/65k+ | dense primal: 4k yes, 16k marginal (2.1 GB S, 29 s solve, blocked Cholesky needed), 65k impossible (34 GB S); dual: any D while N is small (65k and 262k run); routed: 65k / 262k in 0.14 / 0.56 GB; arrowhead 66.5k in 0.68 GB | E1, E4 |
| H1.f | larger D improves generalisation and retention | **only up to the kernel limit** (held-out R^2 0.59 -> 0.90 from D = 256 to 65k, 0.905 at D = inf); a structured tensor-product map beats every D; routing destroys generalisation; retention of exact learners is joint-optimal for every D >= 1k | E4, E5 |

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
