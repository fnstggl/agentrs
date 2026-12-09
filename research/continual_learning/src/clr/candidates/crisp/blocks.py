"""CRISP-lite feature blocks (port of reviews/R3/SYN-WILD/checks/crisp0.py `Affine`, `ReluRF`, `Tensor`, `Local`).

Differences from the prototype (none changes a training-path number when the Round-4 flags are off):
  * parameters are PERSISTED arrays (``state()`` / ``block_from_state``), never regenerated from seeds on load
    (R2-NUM on X1 O6: numpy Generator streams are not guaranteed across releases); they are DRAWN exactly as the
    prototype draws them (same sha256-seeded generator and labels), which the equivalence test relies on;
  * every block has a row-wise ("batch-invariant") evaluation path used by ``CrispLearner.predict``: products are
    reduced with numpy element-wise multiply + sum over the feature axis, which is bitwise independent of how many
    and which rows are in the batch (BLAS gemm is not: measured, see tests). The training path keeps BLAS, exactly as
    the prototype (so statistics and weights are bitwise the prototype's);
  * ``Local`` stores its excluded boxes as given; the learner passes them INFLATED by the Round-4 exclusion margin
    (ADV-EMP O2 change 1). A gate is a deterministic set-membership test (exact comparisons).
"""
from __future__ import annotations

import numpy as np

from .util import rng_of

Array = np.ndarray


def rowdot(F: Array, W: Array) -> Array:
    """(n, D) x (D, k) -> (n, k) with a per-row reduction whose order does not depend on the other rows (bitwise
    batch-invariant; numpy's reduction over the feature axis is identical for every row)."""
    if F.shape[1] == 0:
        return np.zeros((F.shape[0], W.shape[1]))
    F, W = np.ascontiguousarray(F), np.ascontiguousarray(W)      # layout-independent (C order) reduction
    return (F[:, :, None] * W[None, :, :]).sum(axis=1)


class Block:
    kind = "?"
    is_global = True

    def __init__(self, dim: int):
        self.dim = int(dim)

    def feats(self, X: Array) -> Array:                      # training path (BLAS, = prototype)
        raise NotImplementedError

    def feats_rowwise(self, X: Array) -> Array:              # inference path (batch-invariant)
        return self.feats(X)

    def active_on_box(self, lo: Array, hi: Array) -> bool:
        return True

    def spec_bytes(self) -> int:
        return 64

    def state(self) -> dict:
        raise NotImplementedError


class Affine(Block):
    kind = "affine"

    def __init__(self, cols):
        self.cols = np.asarray(cols, np.int64)
        super().__init__(len(self.cols) + 1)

    def feats(self, X: Array) -> Array:
        return np.concatenate([X[:, self.cols], np.ones((len(X), 1))], 1)

    def sup_abs(self, lo: Array, hi: Array, dW: Array) -> Array:
        """exact sup over the box of |dW^T [x, 1]| per output (dW: (dim, k)) — closed form (prototype)."""
        c, hw = (lo + hi) / 2, (hi - lo) / 2
        lin = dW[:-1]
        return np.abs(c[self.cols] @ lin + dW[-1]) + hw[self.cols] @ np.abs(lin)

    def state(self) -> dict:
        return {"kind": "affine", "cols": self.cols.copy()}


class ReluRF(Block):
    """ReLU random features drawn like the prototype (W ~ N(0, 1/d), b ~ N(0, 0.25)) plus a constant column; optional
    centre subtracted from the inputs first."""
    kind = "relu"

    def __init__(self, cols, D: int, seed_label: str, centre=None, W: Array = None, b: Array = None):
        self.cols = np.asarray(cols, np.int64)
        d = len(self.cols)
        if W is None:
            r = rng_of("relu", seed_label)
            W = r.standard_normal((d, D)) / np.sqrt(d)
            b = r.standard_normal(D) * 0.5
        self.W, self.b = np.asarray(W, np.float64), np.asarray(b, np.float64)
        self.seed_label = str(seed_label)
        self.centre = None if centre is None else np.asarray(centre, np.float64)
        super().__init__(self.W.shape[1] + 1)

    def _z(self, X: Array) -> Array:
        Z = X[:, self.cols]
        if self.centre is not None:
            Z = Z - self.centre
        return Z

    def raw(self, X: Array) -> Array:
        return np.concatenate([np.maximum(0.0, self._z(X) @ self.W + self.b), np.ones((len(X), 1))], 1)

    def raw_rowwise(self, X: Array) -> Array:
        return np.concatenate([np.maximum(0.0, rowdot(self._z(X), self.W) + self.b), np.ones((len(X), 1))], 1)

    def feats(self, X: Array) -> Array:
        return self.raw(X)

    def feats_rowwise(self, X: Array) -> Array:
        return self.raw_rowwise(X)

    def spec_bytes(self) -> int:
        return int(self.W.nbytes + self.b.nbytes + 64)

    def state(self) -> dict:
        return {"kind": "relu", "cols": self.cols.copy(), "W": self.W, "b": self.b, "seed_label": self.seed_label,
                "centre": None if self.centre is None else self.centre.copy()}


class Tensor(Block):
    """e (x) relu-RF(x): f = e^T W phi(x) (a linear hypernetwork over the public descriptor e). Schema-conditional:
    needs the public input layout (which columns are x, which are e)."""
    kind = "tensor"

    def __init__(self, xcols, ecols, D: int, seed_label: str, rf: ReluRF = None):
        self.rf = rf if rf is not None else ReluRF(xcols, D, seed_label)
        self.ecols = np.asarray(ecols, np.int64)
        super().__init__(len(self.ecols) * self.rf.dim)

    def _outer(self, E: Array, P: Array) -> Array:
        return (E[:, :, None] * P[:, None, :]).reshape(len(E), -1)

    def feats(self, X: Array) -> Array:
        return self._outer(X[:, self.ecols], self.rf.raw(X))

    def feats_rowwise(self, X: Array) -> Array:
        return self._outer(X[:, self.ecols], self.rf.raw_rowwise(X))

    def spec_bytes(self) -> int:
        return self.rf.spec_bytes() + 64

    def state(self) -> dict:
        return {"kind": "tensor", "ecols": self.ecols.copy(), "rf": self.rf.state()}


class Local(Block):
    """Centred ReLU random features times the exact gate 1[x in [lo, hi]] * prod_k 1[x not in excluded box k]."""
    is_global = False
    kind = "local"

    def __init__(self, cols, D: int, seed_label: str, lo: Array, hi: Array, excluded, rf: ReluRF = None):
        lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
        self.rf = rf if rf is not None else ReluRF(cols, D, seed_label, centre=(lo + hi)[np.asarray(cols)] / 2)
        self.lo, self.hi = lo.copy(), hi.copy()
        if isinstance(excluded, tuple) and len(excluded) == 2 and isinstance(excluded[0], np.ndarray) \
                and excluded[0].ndim == 2:
            self.ex_lo, self.ex_hi = np.asarray(excluded[0], np.float64), np.asarray(excluded[1], np.float64)
        else:
            self.ex_lo = np.array([e[0] for e in excluded]) if len(excluded) else np.zeros((0, len(lo)))
            self.ex_hi = np.array([e[1] for e in excluded]) if len(excluded) else np.zeros((0, len(lo)))
        super().__init__(self.rf.dim)

    def gate(self, X: Array) -> Array:
        g = np.all((X >= self.lo) & (X <= self.hi), axis=1)
        if len(self.ex_lo) and g.any():
            idx = np.flatnonzero(g)
            Xi = X[idx]
            inside_any = np.any(np.all((Xi[:, None, :] >= self.ex_lo[None]) & (Xi[:, None, :] <= self.ex_hi[None]),
                                       axis=2), axis=1)
            g[idx[inside_any]] = False
        return g

    def feats(self, X: Array) -> Array:
        F = np.zeros((len(X), self.dim))
        g = self.gate(X)
        if g.any():
            F[g] = self.rf.raw(X[g])
        return F

    def feats_rowwise(self, X: Array) -> Array:
        F = np.zeros((len(X), self.dim))
        g = self.gate(X)
        if g.any():
            F[g] = self.rf.raw_rowwise(X[g])
        return F

    def active_on_box(self, lo: Array, hi: Array) -> bool:
        if np.any(hi < self.lo) or np.any(lo > self.hi):
            return False
        if len(self.ex_lo):                                  # box entirely inside an excluded box -> inactive
            inside = np.all((lo[None] >= self.ex_lo) & (hi[None] <= self.ex_hi), axis=1)
            if inside.any():
                return False
        return True

    def spec_bytes(self) -> int:
        return 8 * (4 * len(self.lo) + 2 * self.ex_lo.size) + 64 + self.rf.spec_bytes()

    def state(self) -> dict:
        return {"kind": "local", "lo": self.lo.copy(), "hi": self.hi.copy(), "ex_lo": self.ex_lo.copy(),
                "ex_hi": self.ex_hi.copy(), "rf": self.rf.state()}


def _rf_from_state(s: dict) -> ReluRF:
    return ReluRF(s["cols"], 0, s["seed_label"], centre=s["centre"], W=s["W"], b=s["b"])


def block_from_state(s: dict) -> Block:
    k = s["kind"]
    if k == "affine":
        return Affine(s["cols"])
    if k == "relu":
        return _rf_from_state(s)
    if k == "tensor":
        rf = _rf_from_state(s["rf"])
        return Tensor(rf.cols, s["ecols"], 0, rf.seed_label, rf=rf)
    if k == "local":
        rf = _rf_from_state(s["rf"])
        return Local(rf.cols, 0, rf.seed_label, s["lo"], s["hi"], (np.asarray(s["ex_lo"]), np.asarray(s["ex_hi"])),
                     rf=rf)
    raise ValueError(f"unknown block kind {k!r}")
