"""H1 prototypes: High-Dimensional Analytic Memory (HDAM).

All learners keep a FIXED (seeded, content-hashed) nonlinear feature map z = phi(x) in R^D and a linear readout fitted
by cumulative ridge. They differ only in WHICH statistic of the history they keep and how they solve:

  DenseExact        (S, B) dense, Cholesky                    exact joint ridge          O(D^2) persistent
  HybridExact       raw (X, Y) while cheaper, else (S, B)     exact joint ridge          O(min(N d_in, D^2))
  RoutedBlockMemory one-hot-block features (fixed LSH router) exact joint ridge          O(D b)  (S block-diagonal)
                    [+ global dense features g: "arrowhead"]  exact (Schur complement)   O(D (b + g) + g^2)
  SparseWTAMemory   k-of-D winner-take-all features, sparse S exact statistic, CG solve  O(nnz(S)) (grows to D^2)
                                                              with certified residual
  FDSketchRidge     Frequent-Directions sketch of S + exact B bounded-approximate        O(ell D + D m)
  DiagRidge         diag(S) + exact B ("normalised Hebbian")  approximate, no bound      O(D m)

Everything is float64. Learners follow clr.core.Learner (observe / end_task / predict / state_dict / load_state_dict /
resources). No learner uses task ids.
"""
from __future__ import annotations

import hashlib
from typing import Optional

import numpy as np
import scipy.sparse as sp
from scipy import linalg as sla

from clr.analytic import FeatureMap
from clr.core import BaseLearner, nbytes_of

Array = np.ndarray


def targets(y: Array, out_dim: int, classification: bool) -> Array:
    if classification:
        Y = np.zeros((len(y), out_dim))
        Y[np.arange(len(y)), np.asarray(y).astype(int)] = 1.0
        return Y
    return np.asarray(y, np.float64).reshape(len(y), -1)


def blocked_cholesky_solve(A: Array, B: Array, bs: int = 4096) -> Array:
    """Solve A X = B (A SPD, overwritten by its lower Cholesky factor) with 4,096-blocked Cholesky and blocked triangular
    solves. Needed because LAPACK potrf on a single >= 2^31-byte matrix (D = 16,384 float64) segfaulted on this
    numpy/scipy-openblas build (E1); every BLAS call here touches at most an (n x bs) panel."""
    n = A.shape[0]
    blocks = [(k, min(k + bs, n)) for k in range(0, n, bs)]
    for k0, k1 in blocks:
        Lkk = np.linalg.cholesky(A[k0:k1, k0:k1])
        A[k0:k1, k0:k1] = Lkk
        if k1 < n:
            A[k1:, k0:k1] = sla.solve_triangular(Lkk, A[k1:, k0:k1].T, lower=True, check_finite=False).T
            for j0, j1 in blocks:
                if j0 >= k1:
                    A[j0:, j0:j1] -= A[j0:, k0:k1] @ A[j0:j1, k0:k1].T
    Y = np.array(B, dtype=np.float64, copy=True)
    for i, (i0, i1) in enumerate(blocks):                       # forward: L y = b
        for j0, j1 in blocks[:i]:
            Y[i0:i1] -= A[i0:i1, j0:j1] @ Y[j0:j1]
        Y[i0:i1] = sla.solve_triangular(A[i0:i1, i0:i1], Y[i0:i1], lower=True, check_finite=False)
    for i in range(len(blocks) - 1, -1, -1):                    # backward: L^T x = y
        i0, i1 = blocks[i]
        for j0, j1 in blocks[i + 1:]:
            Y[i0:i1] -= A[j0:j1, i0:i1].T @ Y[j0:j1]
        Y[i0:i1] = sla.solve_triangular(A[i0:i1, i0:i1], Y[i0:i1], lower=True, trans="T", check_finite=False)
    return Y


def chol_append(Lc: Array, Kno: Array, Knn: Array, lam: float) -> Array:
    """Lower Cholesky factor of [[K, Kno^T], [Kno, Knn]] + lam I from the factor Lc of K + lam I (block append,
    O(n0^2 m + m^3) instead of O((n0+m)^3)). Deterministic given the same sequence of blocks."""
    n0, m = Lc.shape[0], Knn.shape[0]
    out = np.zeros((n0 + m, n0 + m))
    out[:n0, :n0] = Lc
    C = sla.solve_triangular(Lc, Kno.T, lower=True, check_finite=False).T if n0 else np.zeros((m, 0))
    out[n0:, :n0] = C
    out[n0:, n0:] = np.linalg.cholesky(Knn + lam * np.eye(m) - C @ C.T)
    return out


def _sha(*arrs) -> str:
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------------------------------------------
# Dense exact (primal) and hybrid exact (dual until the primal statistic becomes cheaper)
# ---------------------------------------------------------------------------------------------------------------------
class DenseExact(BaseLearner):
    """Exact cumulative ridge over D dense random features; persists (S, B) = D(D+1)... floats."""

    def __init__(self, in_dim: int, out_dim: int, D: int, kind: str = "relu", lam: float = 1e-3, seed: int = 0,
                 scale: float = 1.0, classification: bool = False):
        super().__init__()
        self.fmap = FeatureMap(kind, in_dim, D - 1, seed=seed, scale=scale, bias=True)
        self.D, self.out_dim, self.lam, self.classification = D, out_dim, lam, classification
        self.S = np.zeros((D, D))
        self.B = np.zeros((D, out_dim))
        self.n = 0
        self._W: Optional[Array] = None
        self.name = f"dense[{kind}{D},lam={lam:g}]"

    def observe(self, x, y, task_id=None):
        Z = self.fmap(x)
        Y = targets(y, self.out_dim, self.classification)
        # column-blocked accumulation: a single Z.T @ Z with a 16,384 x 16,384 output segfaulted inside BLAS on this
        # build (E1, reproduced twice); 4,096-column blocks avoid it and give the same sums block by block.
        for j in range(0, self.D, 4096):
            self.S[:, j:j + 4096] += Z.T @ Z[:, j:j + 4096]
        self.B += Z.T @ Y
        self.n += len(Z)
        self._W = None
        self.train_flops += 2.0 * len(Z) * self.D * (self.D + self.out_dim)

    @property
    def W(self) -> Array:
        if self._W is None:
            A = self.S.copy()
            A[np.diag_indices(self.D)] += self.lam
            if self.D > 8192:
                self._W = blocked_cholesky_solve(A, self.B)
            else:
                self._W = sla.cho_solve(sla.cho_factor(A, lower=True, check_finite=False, overwrite_a=True), self.B,
                                        check_finite=False)
            self.train_flops += self.D ** 3 / 3.0
        return self._W

    def predict(self, x, task_id=None):
        return self.fmap(x) @ self.W

    def state_dict(self):
        return {"fmap": self.fmap.config(), "S": self.S, "B": self.B, "n": self.n, "lam": self.lam}

    def load_state_dict(self, sd):
        self.fmap = FeatureMap.from_config(sd["fmap"])
        self.S, self.B, self.n = np.array(sd["S"]), np.array(sd["B"]), int(sd["n"])
        self._W = None

    def resources(self):
        D, m, i = self.D, self.out_dim, self.fmap.in_dim
        return {"n_params_total": D * m, "n_fixed_feature_params": i * (D - 1),
                "persistent_bytes": nbytes_of(self.S) + nbytes_of(self.B),
                "persistent_bytes_packed": 8 * (D * (D + 1) // 2 + D * m), "stored_samples": 0,
                "active_flops_per_query": 2 * i * D + 2 * D * m, "train_flops": self.train_flops}


class HybridExact(BaseLearner):
    """Exact cumulative ridge whose persistent state is min(raw history, primal statistic).

    While N*(d_in + m) < D(D+1)/2 + D*m it stores raw (X, Y) and solves the dual (kernel) form
    alpha = (Z Z^T + lam I)^{-1} Y, W = Z^T alpha, identical to the primal ridge in exact arithmetic (the Gram matrix
    is a cache, extended incrementally, not persistent). When the raw history becomes larger than the packed primal
    statistic it materialises (S, B) and drops the raw data. Storage optimal up to constants (PROPOSAL.md T2).
    `force` = "dual" | "primal" | None. Features are generated in column chunks, so D = 65,536+ never materialises
    an N x D matrix.
    """

    def __init__(self, in_dim: int, out_dim: int, D: int, kind: str = "rff", lam: float = 1e-3, seed: int = 0,
                 scale: float = 1.0, classification: bool = False, force: Optional[str] = None,
                 feat_chunk: int = 4096):
        super().__init__()
        self.in_dim, self.out_dim, self.D, self.kind, self.lam = in_dim, out_dim, D, kind, lam
        self.seed, self.scale, self.classification, self.force, self.feat_chunk = seed, scale, classification, force, feat_chunk
        self.chunks = []
        left, c = D - 1, 0
        while left > 0:
            w = min(feat_chunk, left)
            self.chunks.append(FeatureMap(kind, in_dim, w, seed=seed * 100003 + c, scale=scale, bias=False))
            left -= w
            c += 1
        if kind == "rff":   # FeatureMap.rff scales by sqrt(2/out_dim) per chunk; rescale to sqrt(2/(D-1)) overall
            self._cscale = [np.sqrt(ch.out_dim / (D - 1)) for ch in self.chunks]
        else:
            self._cscale = [1.0 for _ in self.chunks]
        self.X = np.zeros((0, in_dim))
        self.Y = np.zeros((0, out_dim))
        self.K = np.zeros((0, 0))
        self.S: Optional[Array] = None
        self.B: Optional[Array] = None
        self.n = 0
        self.bounds: list[int] = []   # observe() batch sizes: the Gram cache is rebuilt with the SAME blocking on load
        self._zc: list = []           # dual-mode feature cache (not persistent)
        self._W = None
        self.name = f"hybrid[{kind}{D},lam={lam:g}]"

    def _feats(self, x):
        for ch, s in zip(self.chunks, self._cscale):
            yield ch(x) * s

    def phi(self, x) -> Array:
        return np.concatenate(list(self._feats(x)) + [np.ones((len(x), 1))], axis=1)

    def gram(self, Xa: Array, Xb: Array) -> Array:
        K = np.ones((len(Xa), len(Xb)))                      # bias feature
        for ch, s in zip(self.chunks, self._cscale):
            K += (ch(Xa) * s) @ (ch(Xb) * s).T
        return K

    def _raw_bytes(self, n):
        return 8 * n * (self.in_dim + self.out_dim)

    def _primal_bytes(self):
        return 8 * (self.D * (self.D + 1) // 2 + self.D * self.out_dim)

    @property
    def mode(self):
        return "dual" if self.S is None else "primal"

    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float64)
        Y = targets(y, self.out_dim, self.classification)
        self.n += len(x)
        self._W = None
        if self.S is None:
            if self.force == "primal" or (self.force is None and self._raw_bytes(self.n) > self._primal_bytes()):
                X = np.concatenate([self.X, x]); Yall = np.concatenate([self.Y, Y])
                self.S = np.zeros((self.D, self.D)); self.B = np.zeros((self.D, self.out_dim))
                for s in range(0, len(X), 2048):
                    Z = self.phi(X[s:s + 2048]); self.S += Z.T @ Z; self.B += Z.T @ Yall[s:s + 2048]
                self.X, self.Y, self.K, self._zc = np.zeros((0, self.in_dim)), np.zeros((0, self.out_dim)), np.zeros((0, 0)), []
                return
            self._extend(x, Y)
        else:
            Z = self.phi(x)
            self.S += Z.T @ Z
            self.B += Z.T @ Y

    def _extend(self, x, Y):
        """Append a batch in dual mode. Features of stored inputs are cached (float64, chunk-wise, a non-persistent
        cache of N x D numbers); each sample's features are computed once, in the batch it arrived with, so a reload
        that replays the same batch boundaries rebuilds bit-identical caches."""
        self.bounds.append(len(x))
        Zn = [ch(x) * s for ch, s in zip(self.chunks, self._cscale)]
        Kno = np.ones((len(x), len(self.X)))
        Knn = np.ones((len(x), len(x)))
        for c, z in enumerate(Zn):
            if len(self.X):
                Kno += z @ self._zc[c][:len(self.X)].T
            Knn += z @ z.T
        if not hasattr(self, "_zc") or self._zc is None or len(self._zc) == 0:
            self._zc = [np.zeros((0, ch.out_dim)) for ch in self.chunks]
        n0 = len(self.X)
        for c, z in enumerate(Zn):                      # amortised-growth buffers
            buf = self._zc[c]
            if buf.shape[0] < n0 + len(x):
                nb = np.zeros((max(2 * buf.shape[0], n0 + len(x), 256), buf.shape[1]))
                nb[:n0] = buf[:n0]
                buf = nb
            buf[n0:n0 + len(x)] = z
            self._zc[c] = buf
        self.K = chol_append(self.K, Kno, Knn, self.lam)      # self.K holds the Cholesky factor of Gram + lam I
        self.X, self.Y = np.concatenate([self.X, x]), np.concatenate([self.Y, Y])

    @property
    def W(self) -> Array:
        if self._W is None:
            if self.S is None:
                if self.n == 0:
                    return np.zeros((self.D, self.out_dim))
                alpha = sla.cho_solve((self.K, True), self.Y, check_finite=False)
                parts = [self._zc[c][:self.n].T @ alpha for c in range(len(self.chunks))]
                self._W = np.concatenate(parts + [alpha.sum(0, keepdims=True)], axis=0)
            else:
                A = self.S + self.lam * np.eye(self.D)
                self._W = sla.cho_solve(sla.cho_factor(A, lower=True, check_finite=False, overwrite_a=True), self.B,
                                        check_finite=False)
        return self._W

    def predict(self, x, task_id=None):
        x = np.asarray(x, np.float64)
        W = self.W
        out = np.tile(W[-1], (len(x), 1))
        o = 0
        for ch, s in zip(self.chunks, self._cscale):
            out += (ch(x) * s) @ W[o:o + ch.out_dim]
            o += ch.out_dim
        return out

    def state_dict(self):
        sd = {"cfg": [self.in_dim, self.out_dim, self.D, self.kind, self.lam, self.seed, self.scale,
                      self.classification, self.feat_chunk],
              "fsha": _sha(*[c.W for c in self.chunks]), "n": self.n}
        if self.S is None:
            sd["X"], sd["Y"], sd["bounds"] = self.X, self.Y, np.array(self.bounds, np.int64)
        else:
            sd["S"], sd["B"] = self.S, self.B
        return sd

    def load_state_dict(self, sd):
        if sd["fsha"] != _sha(*[c.W for c in self.chunks]):
            raise RuntimeError("feature map mismatch")
        self.n = int(sd["n"])
        self._W = None
        if "S" in sd:
            self.S, self.B = np.array(sd["S"]), np.array(sd["B"])
            self.X, self.Y, self.K = np.zeros((0, self.in_dim)), np.zeros((0, self.out_dim)), np.zeros((0, 0))
        else:
            self.S = None
            X, Y = np.array(sd["X"]), np.array(sd["Y"])
            self.X, self.Y, self.K, self.bounds = np.zeros((0, self.in_dim)), np.zeros((0, self.out_dim)), np.zeros((0, 0)), []
            self._zc = []
            o = 0
            for nb in np.asarray(sd["bounds"]).tolist():     # replay the incremental Gram build: bit-identical cache
                self._extend(X[o:o + nb], Y[o:o + nb])
                o += nb

    def resources(self):
        pb = self._raw_bytes(self.n) if self.mode == "dual" else self._primal_bytes()
        return {"D": self.D, "n_params_total": self.D * self.out_dim, "persistent_bytes": pb, "mode": self.mode,
                "stored_samples": self.n if self.mode == "dual" else 0,
                "active_flops_per_query": 2 * self.in_dim * self.D + 2 * self.D * self.out_dim,
                "train_flops": self.train_flops}


class KernelExact(BaseLearner):
    """D = infinity limit of HybridExact(rff): exact kernel ridge with k(x,y) = exp(-s^2 |x-y|^2 / (2 d_in)) + 1.
    Stores raw history (persistent bytes grow with N)."""

    def __init__(self, in_dim: int, out_dim: int, lam: float = 1e-3, scale: float = 1.0,
                 classification: bool = False):
        super().__init__()
        self.in_dim, self.out_dim, self.lam, self.scale, self.classification = in_dim, out_dim, lam, scale, classification
        self.X = np.zeros((0, in_dim)); self.Y = np.zeros((0, out_dim)); self.K = np.zeros((0, 0))
        self.bounds: list[int] = []
        self._alpha = None
        self.name = f"kernel[rbf,D=inf,lam={lam:g}]"

    def k(self, A, B):
        d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2 * A @ B.T
        return np.exp(-self.scale ** 2 * np.maximum(d2, 0) / (2 * self.in_dim)) + 1.0

    def observe(self, x, y, task_id=None):
        self._extend(np.asarray(x, np.float64), targets(y, self.out_dim, self.classification))

    def _extend(self, x, Y):
        self.bounds.append(len(x))
        self.K = chol_append(self.K, self.k(x, self.X), self.k(x, x), self.lam)
        self.X, self.Y = np.concatenate([self.X, x]), np.concatenate([self.Y, Y])
        self._alpha = None

    def predict(self, x, task_id=None):
        if len(self.X) == 0:
            return np.zeros((len(x), self.out_dim))
        if self._alpha is None:
            self._alpha = sla.cho_solve((self.K, True), self.Y, check_finite=False)
        return self.k(np.asarray(x, np.float64), self.X) @ self._alpha

    def state_dict(self):
        return {"X": self.X, "Y": self.Y, "lam": self.lam, "scale": self.scale,
                "bounds": np.array(self.bounds, np.int64)}

    def load_state_dict(self, sd):
        X, Y = np.array(sd["X"]), np.array(sd["Y"])
        self.X, self.Y, self.K, self.bounds = np.zeros((0, self.in_dim)), np.zeros((0, self.out_dim)), np.zeros((0, 0)), []
        o = 0
        for nb in np.asarray(sd["bounds"]).tolist():       # same blocking as the original run -> bit-identical cache
            self._extend(X[o:o + nb], Y[o:o + nb]); o += nb
        self._alpha = None

    def resources(self):
        n = len(self.X)
        return {"D": "inf", "persistent_bytes": 8 * n * (self.in_dim + self.out_dim), "stored_samples": n,
                "active_flops_per_query": 2 * n * (self.in_dim + self.out_dim)}


# ---------------------------------------------------------------------------------------------------------------------
# Routed block memory (+ optional global "arrowhead" features)
# ---------------------------------------------------------------------------------------------------------------------
class LSHRouter:
    """Fixed random-hyperplane router: block = bits of sign(x P), 2^bits blocks. Data-independent, seeded."""

    def __init__(self, in_dim: int, bits: int, seed: int):
        r = np.random.default_rng(seed + 7_777_777)
        self.P = r.standard_normal((in_dim, bits))
        if bits <= in_dim:   # orthonormal hyperplanes: for isotropic inputs the bits are independent fair coins
            self.P = np.linalg.qr(self.P)[0]
        self.bits = bits
        self.pow = (1 << np.arange(bits)).astype(np.int64)

    def __call__(self, x: Array) -> Array:
        return ((np.asarray(x, np.float64) @ self.P) > 0).astype(np.int64) @ self.pow

    @property
    def n_blocks(self) -> int:
        return 1 << self.bits


class RoutedBlockMemory(BaseLearner):
    """z(x) = [phi_g(x) (g dims, optional), e_{r(x)} (x) phi_l(x) (B blocks of b dims)], D_local = B*b.

    Because exactly one local block is active per input, the local part of S = sum z z^T is EXACTLY block-diagonal,
    and the global-local coupling is a dense g x D "arrow". The cumulative ridge on the full feature vector is solved
    exactly: blockwise Cholesky (g = 0) or Schur complement on the g x g global system (g > 0).

    Protected blocks (g = 0 only): `protect(js)` makes those block statistics read-only; training samples routed to a
    protected block are rejected (counted). Inputs routed to a block that receives no update keep BIT-IDENTICAL
    predictions (no code path writes that block's arrays; checked by `block_checksums`).
    """

    def __init__(self, in_dim: int, out_dim: int, bits: int, block_dim: int, kind: str = "relu", lam: float = 1e-3,
                 seed: int = 0, scale: float = 1.0, classification: bool = False, global_dim: int = 0,
                 lam_global: Optional[float] = None, gkind: Optional[str] = None, gscale: Optional[float] = None):
        super().__init__()
        self.in_dim, self.out_dim, self.b, self.lam, self.g = in_dim, out_dim, block_dim, lam, global_dim
        self.lam_g = lam if lam_global is None else lam_global
        self.classification = classification
        self.router = LSHRouter(in_dim, bits, seed)
        self.nb = self.router.n_blocks
        self.floc = FeatureMap(kind, in_dim, block_dim - 1, seed=seed, scale=scale, bias=True)
        self.fglob = (FeatureMap(gkind or kind, in_dim, global_dim - 1, seed=seed + 1, scale=gscale or scale, bias=True)
                      if global_dim > 0 else None)
        nb, b, m, g = self.nb, block_dim, out_dim, global_dim
        self.L = np.zeros((nb, b, b))
        self.Bl = np.zeros((nb, b, m))
        self.cnt = np.zeros(nb, np.int64)
        if g > 0:
            self.G = np.zeros((g, g))
            self.Bg = np.zeros((g, m))
            self.C = np.zeros((nb, b, g))
        self.dirty = set(range(nb))
        self._fac = [None] * nb          # per-block Cholesky factors (cache, not persistent)
        self.Wl = np.zeros((nb, b, m))   # cache
        self.Wg = np.zeros((g, m)) if g > 0 else None
        self._KC = np.zeros((nb, b, g)) if g > 0 else None
        self._KB = np.zeros((nb, b, m)) if g > 0 else None
        self._stale = True
        self.protected: set[int] = set()
        self.rejected = 0
        self.name = f"routed[{kind},B={nb},b={b},g={g},lam={lam:g}]"

    @property
    def D(self) -> int:
        return self.nb * self.b + self.g

    # -- training ---------------------------------------------------------------------------------------------------
    def protect(self, blocks) -> None:
        if self.g > 0:
            raise ValueError("protection requires g = 0 (the global part couples all blocks)")
        for j in blocks:
            self.protected.add(int(j))

    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float64)
        Y = targets(y, self.out_dim, self.classification)
        r = self.router(x)
        if self.protected:
            keep = ~np.isin(r, list(self.protected))
            self.rejected += int((~keep).sum())
            x, Y, r = x[keep], Y[keep], r[keep]
            if len(x) == 0:
                return
        Zl = self.floc(x)
        Zg = self.fglob(x) if self.g > 0 else None
        order = np.argsort(r, kind="stable")
        rs = r[order]
        cuts = np.flatnonzero(np.diff(rs)) + 1
        for idx in np.split(order, cuts):
            j = int(r[idx[0]])
            Zj = Zl[idx]
            self.L[j] += Zj.T @ Zj
            self.Bl[j] += Zj.T @ Y[idx]
            if self.g > 0:
                self.C[j] += Zj.T @ Zg[idx]
            self.cnt[j] += len(idx)
            self.dirty.add(j)
        if self.g > 0:
            self.G += Zg.T @ Zg
            self.Bg += Zg.T @ Y
        self._stale = True
        self.n_observed += len(x)
        self.train_flops += 2.0 * len(x) * (self.b * (self.b + self.out_dim + self.g) + self.g * (self.g + self.out_dim))

    # -- solve ------------------------------------------------------------------------------------------------------
    def _solve(self) -> None:
        if not self._stale:
            return
        b, lam = self.b, self.lam
        I = np.eye(b)
        for j in sorted(self.dirty):
            fac = sla.cho_factor(self.L[j] + lam * I, lower=True, check_finite=False)
            self._fac[j] = fac
            if self.g == 0:
                self.Wl[j] = sla.cho_solve(fac, self.Bl[j], check_finite=False)
            else:
                self._KC[j] = sla.cho_solve(fac, self.C[j], check_finite=False)
                self._KB[j] = sla.cho_solve(fac, self.Bl[j], check_finite=False)
        self.dirty = set()
        if self.g > 0:
            # Schur complement of the block-diagonal local part
            Sch = self.G + self.lam_g * np.eye(self.g) - np.einsum("jbg,jbh->gh", self.C, self._KC)
            rhs = self.Bg - np.einsum("jbg,jbm->gm", self.C, self._KB)
            self.Wg = sla.cho_solve(sla.cho_factor(Sch, lower=True, check_finite=False), rhs, check_finite=False)
            self.Wl = self._KB - np.einsum("jbg,gm->jbm", self._KC, self.Wg)
        self._stale = False

    def predict(self, x, task_id=None):
        self._solve()
        x = np.asarray(x, np.float64)
        r = self.router(x)
        Zl = self.floc(x)
        out = np.einsum("nb,nbm->nm", Zl, self.Wl[r])
        if self.g > 0:
            out = out + self.fglob(x) @ self.Wg
        return out

    def interference_free_mask(self, x_old: Array, x_new: Array) -> Array:
        """True for old inputs whose block receives none of x_new (their predictions cannot change, g = 0)."""
        return ~np.isin(self.router(x_old), np.unique(self.router(x_new)))

    def block_checksums(self, blocks) -> list[str]:
        return [_sha(self.L[j], self.Bl[j]) for j in blocks]

    # -- persistence ------------------------------------------------------------------------------------------------
    def state_dict(self):
        sd = {"cfg": {"bits": self.router.bits, "b": self.b, "g": self.g, "lam": self.lam, "lam_g": self.lam_g},
              "router_sha": _sha(self.router.P), "floc": self.floc.config(), "L": self.L, "Bl": self.Bl,
              "cnt": self.cnt, "protected": np.array(sorted(self.protected), np.int64)}
        if self.g > 0:
            sd.update({"fglob": self.fglob.config(), "G": self.G, "Bg": self.Bg, "C": self.C})
        return sd

    def load_state_dict(self, sd):
        if sd["router_sha"] != _sha(self.router.P):
            raise RuntimeError("router mismatch")
        self.floc = FeatureMap.from_config(sd["floc"])
        self.L, self.Bl, self.cnt = np.array(sd["L"]), np.array(sd["Bl"]), np.array(sd["cnt"])
        self.protected = set(int(j) for j in np.asarray(sd["protected"]).tolist())
        if self.g > 0:
            self.fglob = FeatureMap.from_config(sd["fglob"])
            self.G, self.Bg, self.C = np.array(sd["G"]), np.array(sd["Bg"]), np.array(sd["C"])
        self.dirty = set(range(self.nb))
        self._stale = True

    def resources(self):
        nb, b, g, m, i = self.nb, self.b, self.g, self.out_dim, self.in_dim
        full = nbytes_of(self.L) + nbytes_of(self.Bl) + (nbytes_of(self.G) + nbytes_of(self.Bg) + nbytes_of(self.C)
                                                       if g else 0)
        packed = 8 * (nb * (b * (b + 1) // 2 + b * m) + (g * (g + 1) // 2 + g * m + nb * b * g if g else 0))
        return {"D": self.D, "n_params_total": self.D * m, "n_params_active": (b + g) * m,
                "n_fixed_feature_params": i * (b - 1 + max(g - 1, 0) + self.router.bits),
                "persistent_bytes": full, "persistent_bytes_packed": packed, "stored_samples": 0,
                "active_flops_per_query": 2 * i * (self.router.bits + b + g) + 2 * (b + g) * m,
                "train_flops": self.train_flops, "rejected": self.rejected,
                "block_load_max": int(self.cnt.max()), "block_load_mean": float(self.cnt.mean())}


# ---------------------------------------------------------------------------------------------------------------------
# k-of-D sparse (winner-take-all) features, exact sparse statistic, CG solve with certified residual
# ---------------------------------------------------------------------------------------------------------------------
class WTAFeatures:
    def __init__(self, in_dim: int, D: int, k: int, seed: int, binary: bool = False):
        r = np.random.default_rng(seed + 31337)
        self.P = r.standard_normal((in_dim, D)) / np.sqrt(in_dim)
        self.c = r.standard_normal(D) * 0.5
        self.D, self.k, self.binary = D, k, binary

    def __call__(self, x: Array, chunk: int = 2048) -> sp.csr_matrix:
        x = np.asarray(x, np.float64)
        rows, cols, vals = [], [], []
        for s in range(0, len(x), chunk):
            h = x[s:s + chunk] @ self.P + self.c
            idx = np.argpartition(-h, self.k - 1, axis=1)[:, :self.k]
            idx.sort(axis=1)
            v = np.take_along_axis(h, idx, axis=1)
            v = np.full_like(v, 1.0 / np.sqrt(self.k)) if self.binary else np.maximum(v, 0.0)
            n = len(idx)
            rows.append(np.repeat(np.arange(s, s + n), self.k))
            cols.append(idx.ravel())
            vals.append(v.ravel())
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(len(x), self.D))


class SparseWTAMemory(BaseLearner):
    """Exact cumulative ridge on k-of-D WTA features; S kept as an exact sparse matrix; solve by block CG to a
    certified tolerance (||W_cg - W*||_F <= ||R||_F / lam, PROPOSAL.md T6), or exactly by sparse LU (`exact=True`)."""

    def __init__(self, in_dim: int, out_dim: int, D: int, k: int, lam: float = 1e-3, seed: int = 0,
                 classification: bool = False, tol: float = 1e-10, maxiter: int = 5000, binary: bool = False,
                 exact: bool = False):
        super().__init__()
        self.feat = WTAFeatures(in_dim, D, k, seed, binary)
        self.in_dim, self.out_dim, self.D, self.k, self.lam = in_dim, out_dim, D, k, lam
        self.classification, self.tol, self.maxiter, self.exact = classification, tol, maxiter, exact
        self.S = sp.csr_matrix((D, D))
        self.B = np.zeros((D, out_dim))
        self.W = np.zeros((D, out_dim))
        self._stale = False
        self.last_iters = 0
        self.last_resid = 0.0
        self.name = f"wta[D={D},k={k},lam={lam:g}]"

    def observe(self, x, y, task_id=None):
        Z = self.feat(x)
        Y = targets(y, self.out_dim, self.classification)
        self.S = (self.S + (Z.T @ Z)).tocsr()
        self.B += Z.T @ Y
        self._stale = True
        self.n_observed += Z.shape[0]

    def _solve(self):
        if not self._stale:
            return
        A = (self.S + self.lam * sp.identity(self.D, format="csr")).tocsr()
        if self.exact:
            import scipy.sparse.linalg as spla
            self.W = np.asarray(spla.spsolve(A.tocsc(), self.B)).reshape(self.D, -1)
            self.last_resid = float(np.linalg.norm(A @ self.W - self.B))
            self._stale = False
            return
        # block CG, warm-started from the previous solution, Jacobi preconditioner
        W = self.W.copy()
        Minv = 1.0 / A.diagonal()
        R = self.B - A @ W
        Zp = Minv[:, None] * R
        P = Zp.copy()
        rz = (R * Zp).sum(0)
        bnorm = max(np.linalg.norm(self.B), 1e-300)
        it = 0
        while it < self.maxiter and np.linalg.norm(R) > self.tol * bnorm:
            AP = A @ P
            alpha = rz / np.maximum((P * AP).sum(0), 1e-300)
            W += P * alpha
            R -= AP * alpha
            Zp = Minv[:, None] * R
            rz_new = (R * Zp).sum(0)
            P = Zp + P * (rz_new / np.maximum(rz, 1e-300))
            rz = rz_new
            it += 1
        R = self.B - A @ W                          # true residual for the certificate
        self.W, self.last_iters, self.last_resid = W, it, float(np.linalg.norm(R))
        self._stale = False

    def certified_weight_error(self) -> float:
        """Upper bound on ||W - W_exact||_F: ||R||_F / lambda_min(A) <= ||R||_F / lam."""
        self._solve()
        return self.last_resid / self.lam

    def predict(self, x, task_id=None):
        self._solve()
        return self.feat(x) @ self.W

    def state_dict(self):
        S = self.S.tocsr()
        return {"cfg": [self.in_dim, self.out_dim, self.D, self.k, self.lam], "fsha": _sha(self.feat.P),
                "S_data": S.data, "S_indices": S.indices, "S_indptr": S.indptr, "B": self.B, "W": self.W}

    def load_state_dict(self, sd):
        if sd["fsha"] != _sha(self.feat.P):
            raise RuntimeError("feature mismatch")
        self.S = sp.csr_matrix((sd["S_data"], sd["S_indices"], sd["S_indptr"]), shape=(self.D, self.D))
        self.B, self.W = np.array(sd["B"]), np.array(sd["W"])
        self._stale = False

    def resources(self):
        nnz = self.S.nnz
        return {"D": self.D, "n_params_total": self.D * self.out_dim, "nnz_S": int(nnz),
                "persistent_bytes": int(nnz * 12 + (self.D + 1) * 4 + 16 * self.D * self.out_dim),
                "dense_S_bytes": 8 * self.D * self.D, "stored_samples": 0,
                "active_flops_per_query": 2 * self.in_dim * self.D + 2 * self.k * self.out_dim,
                "cg_iters_last": self.last_iters, "train_flops": self.train_flops}


# ---------------------------------------------------------------------------------------------------------------------
# Approximate statistics: Frequent Directions sketch, diagonal ("normalised Hebbian")
# ---------------------------------------------------------------------------------------------------------------------
class FDSketchRidge(BaseLearner):
    """Ridge with S replaced by a Frequent-Directions sketch Q^T Q (ell rows), cross-moment B = Z^T Y kept exactly.
    FD guarantee (Ghashami et al. 2016, Thm 1.1): 0 <= S - Q^T Q <= delta I with delta = total shrinkage
    <= ||Z - Z_k||_F^2/(ell-k). We track delta exactly; the solution error bound is in PROPOSAL.md T5."""

    def __init__(self, in_dim: int, out_dim: int, D: int, ell: int, kind: str = "relu", lam: float = 1e-3,
                 seed: int = 0, scale: float = 1.0, classification: bool = False, shift: bool = True):
        super().__init__()
        self.shift = shift   # use Q^T Q + delta I (an upper bound on S) instead of Q^T Q (a lower bound)
        self.fmap = FeatureMap(kind, in_dim, D - 1, seed=seed, scale=scale, bias=True)
        self.D, self.ell, self.out_dim, self.lam, self.classification = D, ell, out_dim, lam, classification
        self.Q = np.zeros((0, D))
        self.B = np.zeros((D, out_dim))
        self.delta = 0.0
        self._W = None
        self.name = f"fd[{kind}{D},ell={ell},lam={lam:g},shift={int(shift)}]"

    def _shrink(self):
        _, s, Vt = np.linalg.svd(self.Q, full_matrices=False)
        if len(s) > self.ell:
            d = s[self.ell - 1] ** 2 if self.ell > 0 else s[0] ** 2
            self.delta += d
            s2 = np.maximum(s[:self.ell] ** 2 - d, 0.0)
            self.Q = np.sqrt(s2)[:, None] * Vt[:self.ell]
        else:
            self.Q = s[:, None] * Vt

    def observe(self, x, y, task_id=None):
        Z = self.fmap(x)
        self.B += Z.T @ targets(y, self.out_dim, self.classification)
        for s in range(0, len(Z), self.ell):
            self.Q = np.vstack([self.Q, Z[s:s + self.ell]])
            if len(self.Q) >= 2 * self.ell:
                self._shrink()
        self._W = None

    @property
    def W(self):
        if self._W is None:
            if len(self.Q) > self.ell:
                self._shrink()
            _, s, Vt = np.linalg.svd(self.Q, full_matrices=False) if len(self.Q) else (None, np.zeros(0), np.zeros((0, self.D)))
            # (V diag(s^2) V^T + lam I)^{-1} B = (B - V diag(s^2/(s^2+lam)) V^T B) / lam
            VtB = Vt @ self.B
            lam = self.lam + (self.delta if self.shift else 0.0)
            self._W = (self.B - Vt.T @ ((s ** 2 / (s ** 2 + lam))[:, None] * VtB)) / lam
        return self._W

    def predict(self, x, task_id=None):
        return self.fmap(x) @ self.W

    def state_dict(self):
        return {"fmap": self.fmap.config(), "Q": self.Q, "B": self.B, "delta": self.delta}

    def load_state_dict(self, sd):
        self.fmap = FeatureMap.from_config(sd["fmap"])
        self.Q, self.B, self.delta = np.array(sd["Q"]), np.array(sd["B"]), float(sd["delta"])
        self._W = None

    def resources(self):
        return {"D": self.D, "n_params_total": self.D * self.out_dim,
                "persistent_bytes": 8 * (self.ell * self.D + self.D * self.out_dim), "fd_delta": self.delta,
                "stored_samples": 0, "active_flops_per_query": 2 * self.fmap.in_dim * self.D + 2 * self.D * self.out_dim}


class DiagWTA(BaseLearner):
    """Normalised Hebbian memory over k-of-D binary WTA codes (SDM / Willshaw-like): W = B / (diag(S) + lam)."""

    def __init__(self, in_dim: int, out_dim: int, D: int, k: int, lam: float = 1e-3, seed: int = 0,
                 classification: bool = False):
        super().__init__()
        self.feat = WTAFeatures(in_dim, D, k, seed, binary=True)
        self.D, self.k, self.out_dim, self.lam, self.classification = D, k, out_dim, lam, classification
        self.d = np.zeros(D)
        self.B = np.zeros((D, out_dim))
        self.name = f"diagwta[D={D},k={k}]"

    def observe(self, x, y, task_id=None):
        Z = self.feat(x)
        self.d += np.asarray(Z.multiply(Z).sum(0)).ravel()
        self.B += Z.T @ targets(y, self.out_dim, self.classification)

    def predict(self, x, task_id=None):
        # each active unit votes with its average stored value; normalise by k so a lone fact is retrieved exactly
        return (self.feat(x) @ (self.B / (self.d + self.lam)[:, None])) / self.k   # = mean over active units of their mean stored value

    def state_dict(self):
        return {"d": self.d, "B": self.B}

    def load_state_dict(self, sd):
        self.d, self.B = np.array(sd["d"]), np.array(sd["B"])

    def resources(self):
        return {"D": self.D, "n_params_total": self.D * self.out_dim,
                "persistent_bytes": 8 * (self.D + self.D * self.out_dim), "stored_samples": 0}


class DiagRidge(BaseLearner):
    """S approximated by diag(S): W = B / (diag(S) + lam). Equivalent to a normalised Hebbian (outer-product) memory."""

    def __init__(self, in_dim: int, out_dim: int, D: int, kind: str = "relu", lam: float = 1e-3, seed: int = 0,
                 scale: float = 1.0, classification: bool = False):
        super().__init__()
        self.fmap = FeatureMap(kind, in_dim, D - 1, seed=seed, scale=scale, bias=True)
        self.D, self.out_dim, self.lam, self.classification = D, out_dim, lam, classification
        self.d = np.zeros(D)
        self.B = np.zeros((D, out_dim))
        self.name = f"diag[{kind}{D},lam={lam:g}]"

    def observe(self, x, y, task_id=None):
        Z = self.fmap(x)
        self.d += (Z * Z).sum(0)
        self.B += Z.T @ targets(y, self.out_dim, self.classification)

    def predict(self, x, task_id=None):
        return self.fmap(x) @ (self.B / (self.d + self.lam)[:, None])

    def state_dict(self):
        return {"fmap": self.fmap.config(), "d": self.d, "B": self.B}

    def load_state_dict(self, sd):
        self.fmap = FeatureMap.from_config(sd["fmap"])
        self.d, self.B = np.array(sd["d"]), np.array(sd["B"])

    def resources(self):
        return {"D": self.D, "n_params_total": self.D * self.out_dim,
                "persistent_bytes": 8 * (self.D + self.D * self.out_dim), "stored_samples": 0}


# ---------------------------------------------------------------------------------------------------------------------
# Structured (tensor-product) features: z = phi(x) (x) [c, 1] for inputs u = [x, c] (context / descriptor c)
# ---------------------------------------------------------------------------------------------------------------------
class TPRChunk:
    """Fixed tensor-product feature block: phi_x(u[:, :split]) (x) [u[:, split:], 1], flattened.
    Encodes the assumption that the output is (close to) linear in the descriptor c given x -- a compositional
    inductive bias (Tensor-Product-Representation style binding of input features with context roles)."""

    def __init__(self, in_dim: int, split: int, dx: int, kind: str, seed: int, scale: float):
        self.fx = FeatureMap(kind, split, dx, seed=seed, scale=scale, bias=False)
        self.split, self.ctx = split, in_dim - split + 1
        self.out_dim = dx * self.ctx
        self.W = self.fx.W

    def __call__(self, u):
        u = np.asarray(u, np.float64)
        fx = self.fx(u[:, :self.split])
        c = np.concatenate([u[:, self.split:], np.ones((len(u), 1))], axis=1)
        return (fx[:, :, None] * c[:, None, :]).reshape(len(u), -1)


def make_tpr(in_dim: int, out_dim: int, split: int, dx: int, kind: str = "rff", lam: float = 1e-2, seed: int = 0,
             scale: float = 1.0, classification: bool = False) -> HybridExact:
    """Exact (dual/primal hybrid) ridge over TPR features; D = dx * (in_dim - split + 1) + 1."""
    D = dx * (in_dim - split + 1) + 1
    L = HybridExact(in_dim, out_dim, D, kind, lam, seed, scale, classification, feat_chunk=D)
    L.chunks = [TPRChunk(in_dim, split, dx, kind, seed, scale)]
    L._cscale = [1.0]
    L.name = f"tpr[{kind}{dx}x{in_dim - split + 1},lam={lam:g}]"
    return L
