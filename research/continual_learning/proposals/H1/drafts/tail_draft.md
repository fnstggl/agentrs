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
