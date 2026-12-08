"""Solver suite for cumulative ridge / linear-Gaussian evidence (DIRECTIVE Part 5 §14 list), with honest labels.

Every solver solves min_W sum ||y_i - W^T z_i||^2 + lam ||W||^2 (equivalently W = (S + lam I)^{-1} B) and carries a
LABEL (DIRECTIVE §14: "only describe methods as exact if they mathematically preserve the relevant objective"):

  exact            — the algorithm returns the exact minimiser in exact arithmetic (direct factorisation or an exact
                     recursion); floating point adds rounding error that grows with the condition number
  exact-to-tol     — iterative: returns a solution with a VERIFIED residual below a stated tolerance and an
                     a-posteriori error certificate; non-convergence RAISES (never returns silently: R2-NUM on X1 O3)
  approximate      — changes the objective (dropped cross-covariances, truncated spectrum, sketch); the dropped part is
                     measured and reported (block-diagonal: omitted cross-covariance norm; truncation: discarded mass)

Streaming (per chunk) solvers: Cholesky on accumulated statistics, Potter square-root covariance RLS, block Woodbury
inverse form (W = P B; with / without re-symmetrisation), innovation-form RLS (W += K (Y - Z W); per-sample
Sherman-Morrison or block; with / without re-symmetrisation), incremental QR (never forms S), Frequent-Directions
sketch. Batch solvers on accumulated statistics: sparse direct (SuperLU), Jacobi-PCG, block-diagonal, truncated
eigendecomposition, Nystrom.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
from scipy import linalg as sla
from scipy import sparse as sp
from scipy.sparse import linalg as spla

Array = np.ndarray


class SolverNotConverged(RuntimeError):
    """An iterative solver did not reach its stated tolerance: the result is NOT returned."""


class Solver:
    name = "base"
    label = "exact"
    streaming = True

    def __init__(self, d: int, k: int, lam: float, dtype=np.float64):
        self.d, self.k, self.lam, self.dtype = int(d), int(k), float(lam), dtype
        self.n = 0
        self.t_update = 0.0
        self.t_solve = 0.0
        self.failures: list[str] = []

    def update(self, Z: Array, Y: Array) -> None:
        t = time.perf_counter()
        self._update(np.asarray(Z, self.dtype), np.asarray(Y, self.dtype).reshape(len(Z), self.k))
        self.n += len(Z)
        self.t_update += time.perf_counter() - t

    def solve(self) -> Array:
        t = time.perf_counter()
        try:
            return np.asarray(self._solve(), np.float64)
        finally:
            self.t_solve += time.perf_counter() - t

    def _update(self, Z, Y):  # pragma: no cover
        raise NotImplementedError

    def _solve(self):  # pragma: no cover
        raise NotImplementedError

    def state_bytes(self) -> int:  # pragma: no cover
        raise NotImplementedError

    def diagnostics(self) -> dict:
        return {}


# =====================================================================================================================
# Statistic-based (accumulate S, B)
# =====================================================================================================================
class _Stats(Solver):
    def __init__(self, d, k, lam, dtype=np.float64):
        super().__init__(d, k, lam, dtype)
        self.S = np.zeros((d, d), dtype)
        self.B = np.zeros((d, k), dtype)

    def _update(self, Z, Y):
        self.S += Z.T @ Z
        self.B += Z.T @ Y

    def A(self) -> Array:
        return self.S + self.lam * np.eye(self.d, dtype=self.dtype)

    def state_bytes(self) -> int:
        return int(self.S.nbytes + self.B.nbytes)


class Cholesky(_Stats):
    name, label = "cholesky", "exact"

    def _solve(self):
        c = sla.cho_factor(self.A(), lower=True)
        return sla.cho_solve(c, self.B)


class SparseDirect(Solver):
    """Accumulate S as a scipy sparse matrix (CSR); solve with SuperLU (direct, exact in arithmetic)."""
    name, label = "sparse_direct", "exact"

    def __init__(self, d, k, lam, dtype=np.float64):
        super().__init__(d, k, lam, dtype)
        self.S = sp.csr_matrix((d, d), dtype=dtype)
        self.B = np.zeros((d, k), dtype)

    def _update(self, Z, Y):
        Zs = sp.csr_matrix(Z)
        self.S = (self.S + (Zs.T @ Zs)).tocsr()
        self.B += np.asarray(Zs.T @ Y)

    def _solve(self):
        A = (self.S + self.lam * sp.identity(self.d, format="csr")).tocsc()
        lu = spla.splu(A)
        return lu.solve(self.B)

    def state_bytes(self) -> int:
        return int(self.S.data.nbytes + self.S.indices.nbytes + self.S.indptr.nbytes + self.B.nbytes)

    def diagnostics(self) -> dict:
        return {"nnz_S": int(self.S.nnz), "density": float(self.S.nnz / self.d ** 2)}


class PCG(_Stats):
    """Jacobi-preconditioned CG on (S + lam I) W = B, per output column. Stops at the stated relative residual;
    the TRUE residual ||B - A W||_F / ||B||_F is recomputed at the end and must be <= rtol, else SolverNotConverged.
    Certificate [THM-src H1 T6]: ||W - W*||_F <= ||R||_F / lambda_min(A) <= ||R||_F / lam."""
    name, label = "pcg", "exact-to-tol"

    def __init__(self, d, k, lam, rtol: float = 1e-10, maxiter: Optional[int] = None, warm: bool = True):
        super().__init__(d, k, lam)
        self.rtol, self.maxiter, self.warm = float(rtol), maxiter or 10 * d, warm
        self.W = np.zeros((d, k))
        self.iters = 0
        self.certificate = None

    def _solve(self):
        A = self.A()
        Minv = 1.0 / np.diag(A)
        W = self.W.copy() if self.warm else np.zeros_like(self.W)
        its = 0
        for j in range(self.k):
            b = self.B[:, j]
            x = W[:, j].copy()
            nb = np.linalg.norm(b) or 1.0
            budget = self.maxiter
            while budget > 0:                      # restart from the TRUE residual until it meets rtol
                r = b - A @ x
                if np.linalg.norm(r) <= self.rtol * nb:
                    break
                z = Minv * r
                p = z.copy()
                rz = r @ z
                for _ in range(budget):
                    Ap = A @ p
                    alpha = rz / (p @ Ap)
                    x = x + alpha * p
                    r = r - alpha * Ap
                    budget -= 1
                    its += 1
                    if np.linalg.norm(r) <= 0.5 * self.rtol * nb:
                        break
                    z = Minv * r
                    rz_new = r @ z
                    p = z + (rz_new / rz) * p
                    rz = rz_new
            W[:, j] = x
        R = self.B - A @ W
        rel = float(np.linalg.norm(R) / max(np.linalg.norm(self.B), 1e-300))
        self.iters = its
        self.certificate = {"true_rel_residual": rel, "W_err_bound_fro": float(np.linalg.norm(R) / self.lam),
                            "iterations": int(its)}
        if rel > self.rtol * 1.0001:
            raise SolverNotConverged(f"PCG: true relative residual {rel:.3e} > rtol {self.rtol:.1e} after "
                                     f"{its} iterations (maxiter {self.maxiter})")
        self.W = W
        return W

    def state_bytes(self) -> int:
        return int(super().state_bytes() + self.W.nbytes)

    def diagnostics(self) -> dict:
        return dict(self.certificate or {})


class BlockDiagonal(_Stats):
    """Solve each diagonal block independently (cross-block covariance OMITTED). Exact iff the omitted blocks are
    zero (factorised support); otherwise approximate. Tracks ||S_off||_F, ||S_off||_F / ||S||_F and ||S_off||_2.
    Only the diagonal blocks need to be stored: state_bytes counts them (the full S is kept here only to MEASURE)."""
    name, label = "block_diagonal", "approximate"

    def __init__(self, d, k, lam, block: int = 16):
        super().__init__(d, k, lam)
        self.block = int(block)

    def _blocks(self):
        return [(s, min(s + self.block, self.d)) for s in range(0, self.d, self.block)]

    def _solve(self):
        W = np.zeros((self.d, self.k))
        for a, b in self._blocks():
            W[a:b] = np.linalg.solve(self.S[a:b, a:b] + self.lam * np.eye(b - a), self.B[a:b])
        return W

    def omitted(self) -> dict:
        off = self.S.copy()
        for a, b in self._blocks():
            off[a:b, a:b] = 0.0
        nf = float(np.linalg.norm(off))
        return {"omitted_fro": nf, "omitted_rel_fro": nf / max(float(np.linalg.norm(self.S)), 1e-300),
                "omitted_2": float(np.linalg.norm(off, 2)) if self.d <= 2048 else None,
                "exact": nf == 0.0}

    def state_bytes(self) -> int:
        return int(sum(8 * (b - a) * (b - a + 1) // 2 for a, b in self._blocks()) + self.B.nbytes)

    def diagnostics(self) -> dict:
        return self.omitted()


class TruncatedEig(_Stats):
    """Keep the top-r eigenpairs of S (V, s); W = V diag(1/(s+lam)) V^T B + (I - V V^T) B / lam. Exact iff
    rank(S) <= r. Reports the discarded spectral mass sum_{i>r} s_i / tr S. (Stored state would be V, s, B.)"""
    name, label = "truncated_eig", "approximate"

    def __init__(self, d, k, lam, rank: int = 32):
        super().__init__(d, k, lam)
        self.r = int(rank)
        self.discarded = None

    def _solve(self):
        s, V = np.linalg.eigh(self.S)
        s, V = s[::-1], V[:, ::-1]
        r = min(self.r, self.d)
        Vr, sr = V[:, :r], s[:r]
        tr = float(max(s.sum(), 1e-300))
        self.discarded = float(max(s[r:].sum(), 0.0) / tr)
        VB = Vr.T @ self.B
        return Vr @ (VB / (sr + self.lam)[:, None]) + (self.B - Vr @ VB) / self.lam

    def state_bytes(self) -> int:
        return int(8 * (self.d * self.r + self.r) + self.B.nbytes)

    def diagnostics(self) -> dict:
        return {"discarded_spectral_fraction": self.discarded, "rank": self.r}


class Nystrom(_Stats):
    """Nystrom approximation of S from m columns sampled proportionally to the diagonal (seeded):
    S ~ C M^+ C^T (C = S[:, J], M = S[J, J]); solved with the Woodbury identity. Approximate."""
    name, label = "nystrom", "approximate"

    def __init__(self, d, k, lam, m: int = 32, seed: int = 0):
        super().__init__(d, k, lam)
        self.m, self.seed = int(m), seed
        self.rel_err = None

    def _solve(self):
        rng = np.random.default_rng(self.seed)
        p = np.clip(np.diag(self.S), 0, None)
        p = p / p.sum() if p.sum() > 0 else None
        J = np.sort(rng.choice(self.d, min(self.m, self.d), replace=False, p=p))
        C = self.S[:, J]
        M = self.S[np.ix_(J, J)]
        s, U = np.linalg.eigh(M)
        keep = s > 1e-12 * max(s.max(), 1e-300)
        F = C @ (U[:, keep] / np.sqrt(s[keep]))          # S_hat = F F^T
        self.rel_err = float(np.linalg.norm(self.S - F @ F.T) / max(np.linalg.norm(self.S), 1e-300))
        # (F F^T + lam I)^{-1} B = (B - F (lam I + F^T F)^{-1} F^T B) / lam
        G = self.lam * np.eye(F.shape[1]) + F.T @ F
        return (self.B - F @ np.linalg.solve(G, F.T @ self.B)) / self.lam

    def state_bytes(self) -> int:
        return int(8 * self.d * self.m + self.B.nbytes)

    def diagnostics(self) -> dict:
        return {"S_rel_err_fro": self.rel_err, "landmarks": self.m}


# =====================================================================================================================
# Recursive forms
# =====================================================================================================================
class PotterSqrtRLS(Solver):
    """Square-root covariance RLS (Potter's algorithm): keeps F with P = F F^T = A^{-1}; per sample
    a = F^T z, beta = 1/(1 + a^T a), gamma = 1/(1 + sqrt(beta)), K = beta F a, F <- F - gamma beta (F a) a^T,
    W <- W + K (y - z^T W). Exact recursion in exact arithmetic; P stays PSD by construction."""
    name, label = "sqrt_rls_potter", "exact"

    def __init__(self, d, k, lam, dtype=np.float64):
        super().__init__(d, k, lam, dtype)
        self.F = np.eye(d, dtype=dtype) / np.sqrt(lam)
        self.W = np.zeros((d, k), dtype)

    def _update(self, Z, Y):
        F, W = self.F, self.W
        for z, y in zip(Z, Y):
            a = F.T @ z
            beta = 1.0 / (1.0 + a @ a)
            gamma = 1.0 / (1.0 + np.sqrt(beta))
            Fa = F @ a
            K = beta * Fa
            W += np.outer(K, y - z @ W)
            F -= (gamma * beta) * np.outer(Fa, a)

    def _solve(self):
        return self.W

    def state_bytes(self) -> int:
        return int(self.F.nbytes + self.W.nbytes)


class WoodburyRLS(Solver):
    """Inverse form: P = A^{-1} updated per chunk by block Woodbury (chunk = all rows passed to update, or one row
    when per_sample=True: Sherman-Morrison). W computed either as P B (``innovation=False``: B accumulated) or by the
    innovation recursion W += K (Y - Z W) (``innovation=True``). ``symmetrize`` re-symmetrises P after each update."""
    label = "exact"

    def __init__(self, d, k, lam, symmetrize: bool = True, innovation: bool = True, per_sample: bool = False,
                 dtype=np.float64):
        super().__init__(d, k, lam, dtype)
        self.P = np.eye(d, dtype=dtype) / lam
        self.W = np.zeros((d, k), dtype)
        self.B = np.zeros((d, k), dtype)
        self.sym, self.innov, self.per_sample = symmetrize, innovation, per_sample
        self.name = (f"woodbury_{'innov' if innovation else 'PB'}_{'sm' if per_sample else 'block'}"
                     f"_{'sym' if symmetrize else 'nosym'}")
        self.min_eig_P = None

    def _chunk(self, Z, Y):
        PZ = self.P @ Z.T
        G = np.eye(len(Z), dtype=self.dtype) + Z @ PZ
        K = np.linalg.solve(G, PZ.T).T
        if self.innov:
            self.W = self.W + K @ (Y - Z @ self.W)
        self.P = self.P - K @ PZ.T
        if self.sym:
            self.P = 0.5 * (self.P + self.P.T)
        self.B += Z.T @ Y

    def _update(self, Z, Y):
        if self.per_sample:
            for i in range(len(Z)):
                self._chunk(Z[i:i + 1], Y[i:i + 1])
        else:
            self._chunk(Z, Y)

    def _solve(self):
        return self.W if self.innov else self.P @ self.B

    def diagnostics(self) -> dict:
        P = np.asarray(self.P, np.float64)
        return {"sym_err_rel": float(np.linalg.norm(P - P.T) / max(np.linalg.norm(P), 1e-300)),
                "min_eig_P": float(np.linalg.eigvalsh(0.5 * (P + P.T)).min())}

    def state_bytes(self) -> int:
        return int(self.P.nbytes + (self.W.nbytes if self.innov else self.B.nbytes))


class IncrementalQR(Solver):
    """Maintains R (upper triangular) and C = Q^T Y of the augmented least-squares system [sqrt(lam) I; Z] W ~ [0; Y]
    by QR of [R; Z_chunk] per chunk. Never forms S (backward-stable; condition number of R is sqrt of that of A)."""
    name, label = "incremental_qr", "exact"

    def __init__(self, d, k, lam, dtype=np.float64):
        super().__init__(d, k, lam, dtype)
        self.R = np.sqrt(lam) * np.eye(d, dtype=dtype)
        self.C = np.zeros((d, k), dtype)

    def _update(self, Z, Y):
        M = np.vstack([self.R, Z])
        T = np.vstack([self.C, Y])
        Q, R = np.linalg.qr(M, mode="reduced")
        self.R = R
        self.C = Q.T @ T

    def _solve(self):
        return sla.solve_triangular(self.R, self.C, lower=False)

    def state_bytes(self) -> int:
        return int(8 * self.d * (self.d + 1) // 2 + self.C.nbytes)


class FrequentDirections(Solver):
    """Frequent-Directions sketch Q (ell x d) of the feature matrix (Ghashami et al. 2016) + exact B; shifted solve
    with A' = Q^T Q + (lam + delta) I (H1 T5: ||W' - W*|| <= delta ||B|| / (lam (lam + delta))). Approximate."""
    name, label = "frequent_directions", "approximate"

    def __init__(self, d, k, lam, ell: int = 32):
        super().__init__(d, k, lam)
        self.ell = int(ell)
        self.Q = np.zeros((0, d))
        self.B = np.zeros((d, k))
        self.delta = 0.0

    def _update(self, Z, Y):
        self.B += Z.T @ Y
        self.Q = np.vstack([self.Q, Z])
        if len(self.Q) >= 2 * self.ell:
            _, s, Vt = np.linalg.svd(self.Q, full_matrices=False)
            if len(s) > self.ell:
                sh = s[self.ell - 1] ** 2
                self.delta += sh
                s2 = np.sqrt(np.clip(s[:self.ell] ** 2 - sh, 0, None))
                self.Q = s2[:, None] * Vt[:self.ell]

    def _solve(self):
        A = self.Q.T @ self.Q + (self.lam + self.delta) * np.eye(self.d)
        return np.linalg.solve(A, self.B)

    def state_bytes(self) -> int:
        return int(8 * 2 * self.ell * self.d + self.B.nbytes)

    def diagnostics(self) -> dict:
        return {"delta": self.delta, "ell": self.ell,
                "W_err_bound_factor": self.delta / (self.lam * (self.lam + self.delta))}


# =====================================================================================================================
# High-accuracy reference
# =====================================================================================================================
def reference_ridge(Z: Array, Y: Array, lam: float, refine: int = 4) -> tuple[Array, dict]:
    """W_ref by QR of the augmented system (float64) + iterative refinement with residuals in long double
    (x86 80-bit extended). Returns W and the final long-double relative residual."""
    Z = np.asarray(Z, np.float64)
    Y = np.asarray(Y, np.float64).reshape(len(Z), -1)
    d = Z.shape[1]
    Za = np.vstack([Z, np.sqrt(lam) * np.eye(d)])
    Ya = np.vstack([Y, np.zeros((d, Y.shape[1]))])
    Q, R = np.linalg.qr(Za)
    W = sla.solve_triangular(R, Q.T @ Ya)
    Zl = Z.astype(np.longdouble)
    Al = Zl.T @ Zl + np.longdouble(lam) * np.eye(d, dtype=np.longdouble)
    Bl = Zl.T @ Y.astype(np.longdouble)
    A64 = np.asarray(Al, np.float64)
    c = sla.cho_factor(A64, lower=True)
    rel = None
    for _ in range(refine):
        Rl = Bl - Al @ W.astype(np.longdouble)
        rel = float(np.linalg.norm(np.asarray(Rl, np.float64)) / max(np.linalg.norm(np.asarray(Bl, np.float64)),
                                                                      1e-300))
        W = W + sla.cho_solve(c, np.asarray(Rl, np.float64))
    Rl = Bl - Al @ W.astype(np.longdouble)
    rel = float(np.linalg.norm(np.asarray(Rl, np.float64)) / max(np.linalg.norm(np.asarray(Bl, np.float64)), 1e-300))
    ev = np.linalg.eigvalsh(A64)
    return W, {"ld_rel_residual": rel, "cond_A": float(ev[-1] / ev[0]), "lam_min_A": float(ev[0])}


def make_solver(spec: dict, d: int, k: int, lam: float) -> Solver:
    kind = spec["kind"]
    kw = {kk: v for kk, v in spec.items() if kk != "kind"}
    table = {"cholesky": Cholesky, "sparse_direct": SparseDirect, "pcg": PCG, "block_diagonal": BlockDiagonal,
             "truncated_eig": TruncatedEig, "nystrom": Nystrom, "sqrt_rls_potter": PotterSqrtRLS,
             "woodbury": WoodburyRLS, "incremental_qr": IncrementalQR, "frequent_directions": FrequentDirections}
    return table[kind](d, k, lam, **kw)
