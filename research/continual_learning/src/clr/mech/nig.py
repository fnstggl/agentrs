"""Conjugate Normal-Inverse-Gamma (NIG) linear-Gaussian mechanism statistics (RES-E, clr.mech).

Model for one output: y = phi(x)^T w + e,  w | s2 ~ N(m0, s2 / alpha I),  s2 ~ IG(a0, b0).
Sufficient statistics with frequency weights w_i >= 0:  G = sum w phi phi^T, h = sum w phi y, yy = sum w y^2,
n = sum w.  Everything is additive (merge / subtract exact in exact arithmetic, tolerance in float64), so a mechanism
version's posterior equals the batch posterior on the multiset of rows committed to it [THM-src: conjugacy; the
same algebra as clr.components.evidence.LinearEvidence and X3's VFML].

Predictive: Student-t with dof 2 a_n, location phi^T m_n, squared scale (b_n / a_n)(1 + phi^T Lambda_n^{-1} phi).
``dof_cap`` caps the predictive dof when scoring (robust scoring: a well-established version must not get Gaussian
tails while a fresh version keeps heavy ones; X3's T4 false-spawn guarantee fails exactly there under heavy-tailed
noise, R2-ROUTE O6 / THEORY-R2 X3-T4).

``FreshTracker`` keeps, for every start position tau of a window, the NIG posterior of a FRESH model fitted on rows
[tau, now) and returns the prequential (one-step-ahead) log predictive of each new row under every such posterior:
the run-length predictive of Bayesian online change-point detection (Adams & MacKay 2007, arXiv:0710.3742 — could
not re-verify this session; the construction is re-derived here) and the alternative of a GLR test with an exact
change point (X3 rule v2).
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

LOG2PI = float(np.log(2 * np.pi))


def t_logpdf(y, loc, scale2, dof):
    """Elementwise Student-t log density (location loc, squared scale scale2, dof)."""
    y, loc, scale2, dof = np.asarray(y, float), np.asarray(loc, float), np.asarray(scale2, float), np.asarray(dof, float)
    z2 = (y - loc) ** 2 / scale2
    return (gammaln((dof + 1) / 2) - gammaln(dof / 2) - 0.5 * np.log(dof * np.pi * scale2)
            - (dof + 1) / 2 * np.log1p(z2 / dof))


class NIG:
    """NIG statistics + cached posterior for one output over a fixed feature map of dimension F."""

    __slots__ = ("F", "alpha", "a0", "b0", "m0", "G", "h", "yy", "n", "_post")

    def __init__(self, F: int, alpha: float = 1e-2, a0: float = 3.0, b0: float = 0.03, m0=None):
        self.F, self.alpha, self.a0, self.b0 = int(F), float(alpha), float(a0), float(b0)
        self.m0 = None if m0 is None else np.asarray(m0, float).reshape(self.F).copy()
        self.G = np.zeros((self.F, self.F))
        self.h = np.zeros(self.F)
        self.yy = 0.0
        self.n = 0.0
        self._post = None

    # -- statistics ----------------------------------------------------------------------------------------------------
    def add(self, Phi, y, w=None, sign: float = 1.0) -> "NIG":
        Phi = np.asarray(Phi, float).reshape(-1, self.F)
        y = np.asarray(y, float).reshape(len(Phi))
        if w is None:
            self.G += sign * (Phi.T @ Phi)
            self.h += sign * (Phi.T @ y)
            self.yy += sign * float(y @ y)
            self.n += sign * float(len(y))
        else:
            w = np.asarray(w, float).reshape(len(Phi))
            Pw = Phi * w[:, None]
            self.G += sign * (Pw.T @ Phi)
            self.h += sign * (Pw.T @ y)
            self.yy += sign * float((w * y) @ y)
            self.n += sign * float(w.sum())
        self._post = None
        return self

    def sub(self, Phi, y, w=None) -> "NIG":
        return self.add(Phi, y, w, sign=-1.0)

    def iadd_stats(self, other: "NIG", sign: float = 1.0) -> "NIG":
        self.G += sign * other.G
        self.h += sign * other.h
        self.yy += sign * other.yy
        self.n += sign * other.n
        self._post = None
        return self

    def copy(self) -> "NIG":
        c = NIG(self.F, self.alpha, self.a0, self.b0, self.m0)
        c.G, c.h, c.yy, c.n = self.G.copy(), self.h.copy(), float(self.yy), float(self.n)
        return c

    def merged(self, other: "NIG") -> "NIG":
        return self.copy().iadd_stats(other)

    # -- posterior -----------------------------------------------------------------------------------------------------
    def post(self) -> dict:
        if self._post is not None:
            return self._post
        F = self.F
        Lam = self.G + self.alpha * np.eye(F)
        eta = self.h + (self.alpha * self.m0 if self.m0 is not None else 0.0)
        try:
            L = np.linalg.cholesky(Lam)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(Lam + 1e-9 * np.trace(Lam) / F * np.eye(F))
        m = _chol_solve(L, eta)
        quad0 = 0.0 if self.m0 is None else self.alpha * float(self.m0 @ self.m0)
        an = self.a0 + 0.5 * self.n
        bn = max(self.b0 + 0.5 * (self.yy + quad0 - float(m @ eta)), 1e-12)
        Linv = np.linalg.inv(L)
        self._post = {"L": L, "Linv": Linv, "m": m, "an": an, "bn": bn,
                      "logdet": 2.0 * float(np.log(np.diag(L)).sum())}
        return self._post

    def lml(self) -> float:
        """log p(data) under the prior (exact closed form)."""
        p = self.post()
        return float(-0.5 * self.n * LOG2PI + 0.5 * self.F * np.log(self.alpha) - 0.5 * p["logdet"]
                     + self.a0 * np.log(self.b0) - p["an"] * np.log(p["bn"]) + gammaln(p["an"]) - gammaln(self.a0))

    def mean(self, Phi) -> np.ndarray:
        return np.asarray(Phi, float).reshape(-1, self.F) @ self.post()["m"]

    def predictive(self, Phi):
        """(loc, scale2, dof) of the Student-t posterior predictive for every row of Phi."""
        p = self.post()
        Phi = np.asarray(Phi, float).reshape(-1, self.F)
        V = Phi @ p["Linv"].T
        q = (V * V).sum(1)
        return Phi @ p["m"], (p["bn"] / p["an"]) * (1.0 + q), 2.0 * p["an"]

    def logpred(self, Phi, y, dof_cap=None, scale_mult: float = 1.0) -> np.ndarray:
        loc, s2, dof = self.predictive(Phi)
        if dof_cap is not None:
            dof = min(dof, dof_cap)
        return t_logpdf(y, loc, s2 * scale_mult ** 2, dof)

    def noise_var(self) -> float:
        p = self.post()
        return p["bn"] / max(p["an"] - 1.0, 1e-9)

    def epistemic_var(self, Phi) -> np.ndarray:
        p = self.post()
        V = np.asarray(Phi, float).reshape(-1, self.F) @ p["Linv"].T
        return (V * V).sum(1) * self.noise_var()

    # -- persistence ---------------------------------------------------------------------------------------------------
    def state(self) -> dict:
        d = {"F": self.F, "alpha": self.alpha, "a0": self.a0, "b0": self.b0, "G": self.G.copy(), "h": self.h.copy(),
             "yy": float(self.yy), "n": float(self.n)}
        if self.m0 is not None:
            d["m0"] = self.m0.copy()
        return d

    @staticmethod
    def from_state(d: dict) -> "NIG":
        s = NIG(int(d["F"]), float(d["alpha"]), float(d["a0"]), float(d["b0"]), d.get("m0"))
        s.G, s.h = np.array(d["G"], float), np.array(d["h"], float)
        s.yy, s.n = float(d["yy"]), float(d["n"])
        return s


def _chol_solve(L, b):
    z = np.linalg.solve(L, b) if L.shape[0] < 2 else _tri(L, b, lower=True)
    return _tri(L.T, z, lower=False)


def _tri(A, b, lower):
    from scipy.linalg import solve_triangular
    return solve_triangular(A, b, lower=lower)


def block_lml(Phi, y, alpha, a0, b0, m0=None) -> float:
    s = NIG(Phi.shape[1], alpha, a0, b0, m0)
    s.add(Phi, y)
    return s.lml()


class FreshTracker:
    """Prequential log predictive of fresh NIG models started at every position tau of a window (run lengths).

    Arrays over run starts r = 0..R-1 (aligned with window positions): P (R,F,F) = Lambda^{-1}, h (R,F), yy, n.
    ``step(phi, y)`` returns the log predictive of y under every existing run (fresh since tau, tau < now), then adds
    the row to every run and opens a new run at the current position (whose first prediction is the prior
    predictive of the NEXT row). ``drop(k)`` removes the k oldest runs (window rows committed)."""

    def __init__(self, F: int, alpha: float, a0: float, b0: float, dof_cap=None):
        self.F, self.alpha, self.a0, self.b0, self.dof_cap = int(F), float(alpha), float(a0), float(b0), dof_cap
        self.P = np.zeros((0, self.F, self.F))
        self.h = np.zeros((0, self.F))
        self.yy = np.zeros(0)
        self.n = np.zeros(0)

    def __len__(self):
        return len(self.n)

    def open_run(self):
        self.P = np.concatenate([self.P, (np.eye(self.F) / self.alpha)[None]], 0)
        self.h = np.concatenate([self.h, np.zeros((1, self.F))], 0)
        self.yy = np.concatenate([self.yy, [0.0]])
        self.n = np.concatenate([self.n, [0.0]])

    def predict_logpdf(self, phi, y) -> np.ndarray:
        """log predictive of (phi, y) under each run (before adding it). Shape (R,)."""
        if len(self.n) == 0:
            return np.zeros(0)
        Pphi = self.P @ phi                                   # (R, F)
        m = np.einsum("rij,rj->ri", self.P, self.h)            # posterior means (R, F)
        an = self.a0 + 0.5 * self.n
        bn = np.maximum(self.b0 + 0.5 * (self.yy - (m * self.h).sum(1)), 1e-12)
        q = Pphi @ phi
        loc = m @ phi
        s2 = bn / an * (1.0 + q)
        dof = 2 * an if self.dof_cap is None else np.minimum(2 * an, self.dof_cap)
        return t_logpdf(y, loc, s2, dof)

    def add(self, phi, y):
        if len(self.n) == 0:
            return
        Pphi = self.P @ phi
        den = 1.0 + Pphi @ phi
        self.P = self.P - np.einsum("ri,rj->rij", Pphi, Pphi) / den[:, None, None]
        self.h = self.h + phi[None] * y
        self.yy = self.yy + y * y
        self.n = self.n + 1.0

    def step(self, phi, y) -> np.ndarray:
        """Open a run starting at this row, then return the prequential log predictive of the row under every run
        (entry tau = predictive given rows [tau, now); the last entry is the prior predictive), then absorb it."""
        self.open_run()
        lp = self.predict_logpdf(phi, y)
        self.add(phi, y)
        return lp

    def drop(self, k: int):
        k = int(k)
        if k <= 0:
            return
        self.P, self.h, self.yy, self.n = self.P[k:], self.h[k:], self.yy[k:], self.n[k:]

    def reset(self):
        self.__init__(self.F, self.alpha, self.a0, self.b0, self.dof_cap)
