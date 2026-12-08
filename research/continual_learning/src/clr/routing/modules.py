"""Module library for routing research (Component D, RES-F): Bayesian linear mechanisms on a fixed feature map.

Each module is a conjugate Normal-Inverse-Gamma linear model on a FIXED random-Fourier feature map of the mechanism
input (stored bytes, never regenerated):  w | s2 ~ N(0, s2/alpha I), s2 ~ IG(a0, b0), independent per output channel
with a shared design. Sufficient statistics (A = sum phi phi^T, B = sum phi y^T, yy = sum y^2, n) make updates exact
and order-independent (X3 T1); merging two modules is a sum of statistics. The posterior predictive is Student-t
with 2 a_n degrees of freedom; `loglik` returns its log density summed over channels; `log_marginal` the exact log
evidence (used for merge decisions). A "fresh" module (no data) is the prior predictive and serves as the "new /
unknown context" hypothesis of every router.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import gammaln


class RFF:
    """phi(x) = [sqrt(2/F) cos(x Omega / ell + b), x / ell, 1] (fixed, seeded; bytes stored in state)."""

    def __init__(self, d: int, F: int = 256, ell: float = 1.0, seed: int = 0):
        r = np.random.default_rng(seed)
        self.d, self.F, self.ell = int(d), int(F), float(ell)
        self.Om = r.standard_normal((d, F))
        self.b = r.uniform(0, 2 * np.pi, F)

    @property
    def dim(self) -> int:
        return self.F + self.d + 1

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float64).reshape(-1, self.d) / self.ell
        return np.concatenate([np.sqrt(2.0 / self.F) * np.cos(x @ self.Om + self.b), x, np.ones((len(x), 1))], 1)

    def state(self) -> dict:
        return {"d": self.d, "F": self.F, "ell": self.ell, "Om": self.Om.copy(), "b": self.b.copy()}

    @staticmethod
    def from_state(sd: dict) -> "RFF":
        f = RFF.__new__(RFF)
        f.d, f.F, f.ell = int(sd["d"]), int(sd["F"]), float(sd["ell"])
        f.Om, f.b = np.array(sd["Om"]), np.array(sd["b"])
        return f


class NIGModule:
    """Conjugate NIG linear model, k output channels sharing the design."""

    def __init__(self, D: int, k: int, alpha: float = 1e-2, a0: float = 2.0, b0: float = 0.01, mid: int = 0,
                 refresh_every: int = 1):
        self.D, self.k = int(D), int(k)
        self.refresh_every = int(refresh_every)        # >1: posterior refreshed lazily (stale by < refresh_every rows)
        self._pending = 0
        self.alpha, self.a0, self.b0 = float(alpha), float(a0), float(b0)
        self.A = np.zeros((D, D))
        self.B = np.zeros((D, k))
        self.yy = np.zeros(k)
        self.n = 0.0
        self.mid = int(mid)
        self.frozen = False
        self.version = 0
        self.parent: Optional[int] = None
        self._cache = None

    # -------------------------------------------------------------------------------------------------------------
    def update(self, phi: np.ndarray, y: np.ndarray, w: float = 1.0) -> None:
        if self.frozen:
            raise RuntimeError(f"module {self.mid} is frozen (sealed version)")
        phi = np.asarray(phi).reshape(-1, self.D)
        y = np.asarray(y, np.float64).reshape(len(phi), self.k)
        self.A += w * phi.T @ phi
        self.B += w * phi.T @ y
        self.yy += w * (y * y).sum(0)
        self.n += w * len(phi)
        self._pending += len(phi)
        if self._pending >= self.refresh_every or self.n <= len(phi) * w:
            self._cache = None
            self._pending = 0
            if self.refresh_every > 1:                 # the lazy posterior is a function of a stored snapshot
                self._ref = (self.A.copy(), self.B.copy(), self.yy.copy(), float(self.n))

    def absorb(self, other: "NIGModule") -> None:
        self.A += other.A
        self.B += other.B
        self.yy += other.yy
        self.n += other.n
        self._cache = None
        self._pending = 0
        self._ref = None

    def copy(self, mid: int) -> "NIGModule":
        m = NIGModule(self.D, self.k, self.alpha, self.a0, self.b0, mid, self.refresh_every)
        m.A, m.B, m.yy, m.n = self.A.copy(), self.B.copy(), self.yy.copy(), self.n
        return m

    def _post(self):
        if self._cache is None:
            A, B, yy, n = self._ref if (self.refresh_every > 1 and getattr(self, "_ref", None) is not None) \
                else (self.A, self.B, self.yy, self.n)
            L = A + self.alpha * np.eye(self.D)
            cf = cho_factor(L, lower=True)
            M = cho_solve(cf, B)
            an = self.a0 + 0.5 * n
            bn = self.b0 + 0.5 * np.maximum(yy - (B * M).sum(0), 0.0)
            logdet = 2.0 * np.log(np.diag(cf[0])).sum()
            Linv = cho_solve(cf, np.eye(self.D))
            self._cache = (cf, M, an, bn, logdet, Linv)
        return self._cache

    def mean(self, phi: np.ndarray) -> np.ndarray:
        if self.n == 0:
            return np.zeros((len(phi), self.k))
        return phi @ self._post()[1]

    def predictive(self, phi: np.ndarray) -> tuple:
        """(mean (n,k), scale^2 (n,k), dof)"""
        cf, M, an, bn, _, Linv = self._post()
        q = ((phi @ Linv) * phi).sum(1)                            # phi^T Lambda^-1 phi
        s2 = (bn / an)[None, :] * (1.0 + q)[:, None]
        return phi @ M, s2, 2.0 * an

    def loglik(self, phi: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Row-wise log posterior-predictive density of y (Student-t), summed over channels."""
        mu, s2, nu = self.predictive(phi)
        y = np.asarray(y, np.float64).reshape(len(phi), self.k)
        z2 = (y - mu) ** 2 / s2
        c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)
        return (c - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(z2 / nu)).sum(1)

    def sq_err(self, phi: np.ndarray, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, np.float64).reshape(len(phi), self.k)
        return ((y - self.mean(phi)) ** 2).sum(1)

    def log_marginal(self) -> float:
        saved = None
        if self.refresh_every > 1:                               # evidence always from the exact statistics,
            saved = (self._cache, getattr(self, "_ref", None))   # without changing the lazy predictive state
            self._cache, self._ref = None, None
        cf, M, an, bn, logdet, _ = self._post()
        if saved is not None:
            self._cache, self._ref = saved
        k = self.k
        return float(-0.5 * self.n * k * np.log(2 * np.pi) + 0.5 * k * self.D * np.log(self.alpha) - 0.5 * k * logdet
                     + (self.a0 * np.log(self.b0) - an * np.log(bn) + gammaln(an) - gammaln(self.a0)).sum())

    def noise_var(self) -> np.ndarray:
        _, _, an, bn, _, _ = self._post()
        return bn / max(an - 1.0, 1e-9)

    # -------------------------------------------------------------------------------------------------------------
    def state(self) -> dict:
        return {"D": self.D, "k": self.k, "alpha": self.alpha, "a0": self.a0, "b0": self.b0, "A": self.A.copy(),
                "B": self.B.copy(), "yy": self.yy.copy(), "n": float(self.n), "mid": self.mid,
                "frozen": bool(self.frozen), "version": int(self.version),
                "refresh_every": int(self.refresh_every), "pending": int(self._pending),
                "ref": None if getattr(self, "_ref", None) is None else
                [self._ref[0].copy(), self._ref[1].copy(), self._ref[2].copy(), float(self._ref[3])],
                "parent": -1 if self.parent is None else int(self.parent)}

    @staticmethod
    def from_state(sd: dict) -> "NIGModule":
        m = NIGModule(int(sd["D"]), int(sd["k"]), float(sd["alpha"]), float(sd["a0"]), float(sd["b0"]), int(sd["mid"]))
        m.A, m.B, m.yy, m.n = np.array(sd["A"]), np.array(sd["B"]), np.array(sd["yy"]), float(sd["n"])
        m.frozen, m.version = bool(sd["frozen"]), int(sd["version"])
        m.refresh_every, m._pending = int(sd.get("refresh_every", 1)), int(sd.get("pending", 0))
        r = sd.get("ref")
        m._ref = None if r is None else (np.array(r[0]), np.array(r[1]), np.array(r[2]), float(r[3]))
        m.parent = None if int(sd["parent"]) < 0 else int(sd["parent"])
        return m


def merge_gain(a: NIGModule, b: NIGModule) -> float:
    """log p(D_a u D_b) - log p(D_a) - log p(D_b) (> 0: one mechanism explains both better, Bayes decision)."""
    m = a.copy(-1)
    m.absorb(b)
    return m.log_marginal() - a.log_marginal() - b.log_marginal()


def logsumexp(a: np.ndarray, axis=None) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
    return out.squeeze(axis) if axis is not None else out.reshape(())


def softmax(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    e = np.exp(a - m)
    return e / e.sum(axis=axis, keepdims=True)


def fresh_loglik(phi: np.ndarray, y: np.ndarray, k: int, alpha: float, a0: float, b0: float) -> np.ndarray:
    """Prior predictive log density (the 'new mechanism' hypothesis) without building a module."""
    q = (phi * phi).sum(1) / alpha
    s2 = (b0 / a0) * (1.0 + q)[:, None]
    nu = 2.0 * a0
    y = np.asarray(y, np.float64).reshape(len(phi), k)
    z2 = y ** 2 / s2
    c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)
    return (c - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(z2 / nu)).sum(1)
