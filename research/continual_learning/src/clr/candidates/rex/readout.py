"""REX exact readout (SYN-SIMPLE DESIGN §1.1 'readout library', §1.3 step 3, §2 G1; §6 item 1).

One ``Readout`` per context: A = sum w z z^T (D x D symmetric), B = sum w z t^T, syy = sum w |t|^2, n (rows) — all
float64, exact in exact arithmetic, float64 tolerance in practice. W = (A + Lambda)^{-1} B is solved EAGERLY after every
change (so that prediction never mutates state: the evaluator digests the state before and after every evaluation).
Lambda = diag(lam_x 1_d, lam_psi 1_R, lam_phi 1_H, lam_x) (block ridge prior). Cholesky failures are RECORDED (never
hidden) and the solve is retried with the skip/intercept precision multiplied by 10 until it succeeds; the retries are
counted in ``self.fail`` and reported in diagnostics (G1: "failures are recorded rather than hidden").

Persistence packs A as its upper triangle (8 * D(D+1)/2 bytes, the design's 4 D(D+1) accounting).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import linalg as sla


class Readout:
    def __init__(self, D: int, k: int, lam: np.ndarray, last_used: int = 0):
        self.D, self.k = int(D), int(k)
        self.lam = np.asarray(lam, np.float64).copy()
        self.A = np.zeros((self.D, self.D))
        self.B = np.zeros((self.D, self.k))
        self.syy = 0.0
        self.n = 0.0
        self.events = 0
        self.last_used = int(last_used)
        self.W = np.zeros((self.D, self.k))
        self.fail = 0
        self.sig2_ema = -1.0                     # prequential residual EMA (REX-C detector); < 0 = unset
        self._cf = None

    # --------------------------------------------------------------------------------------------------- algebra
    def add(self, Z: np.ndarray, T: np.ndarray, w: Optional[np.ndarray] = None, sign: float = 1.0) -> None:
        if w is None:
            Zw = Z
            n = float(len(Z))
            yy = float((T * T).sum())
        else:
            Zw = Z * w[:, None]
            n = float(w.sum())
            yy = float((w[:, None] * T * T).sum())
        self.A += sign * (Zw.T @ Z)
        self.B += sign * (Zw.T @ T)
        self.syy += sign * yy
        self.n += sign * n
        self.A = 0.5 * (self.A + self.A.T)

    def factor(self):
        lam = self.lam.copy()
        for _ in range(12):
            try:
                return sla.cho_factor(self.A + np.diag(lam), lower=True, check_finite=True), lam
            except (np.linalg.LinAlgError, ValueError):
                self.fail += 1
                small = lam < np.max(lam)
                lam = np.where(small, lam * 10.0, lam) if np.any(small) else lam * 10.0
        raise np.linalg.LinAlgError("readout: A + Lambda not positive definite after 12 recorded retries")

    def solve(self) -> np.ndarray:
        cf, _ = self.factor()
        self._cf = cf
        self.W = np.ascontiguousarray(sla.cho_solve(cf, self.B, check_finite=False))
        return self.W

    def predict(self, Z: np.ndarray) -> np.ndarray:
        return Z @ self.W

    def resid_var(self) -> float:
        """Long-run in-sample residual variance per output of the cumulative readout (ADV-EMP O2 fix (i)):
        (syy - 2 tr(W^T B) + tr(W^T A W)) / (n k)."""
        if self.n <= 0:
            return 1.0
        r = self.syy - 2.0 * float((self.W * self.B).sum()) + float((self.W * (self.A @ self.W)).sum())
        return max(r / (self.n * self.k), 1e-8)

    def detector_var(self) -> float:
        """sigma^2 of the REX-C detector: the prequential EMA FLOORED by the long-run in-sample residual variance
        (ADV-EMP O2 fix (i)); the prototype's end-of-task prequential EMA alone fired on every new task."""
        return max(self.sig2_ema if self.sig2_ema > 0 else 1.0, self.resid_var())

    def update_ema(self, Z: np.ndarray, T: np.ndarray) -> None:
        if self.n <= 0:
            return
        r2 = float(np.mean((Z @ self.W - T) ** 2))
        self.sig2_ema = r2 if self.sig2_ema < 0 else 0.9 * self.sig2_ema + 0.1 * r2

    def leverage(self, Z: np.ndarray) -> np.ndarray:
        cf = self._cf if self._cf is not None else self.factor()[0]
        G = sla.cho_solve(cf, Z.T, check_finite=False)
        return np.einsum("ij,ji->i", Z, G)

    # ------------------------------------------------------------------------------------------------ persistence
    def state(self) -> dict:
        iu = np.triu_indices(self.D)
        return {"D": self.D, "k": self.k, "lam": self.lam.copy(), "A_packed": self.A[iu].copy(), "B": self.B.copy(),
                "syy": float(self.syy), "n": float(self.n), "events": int(self.events),
                "last_used": int(self.last_used), "W": self.W.copy(), "fail": int(self.fail),
                "sig2_ema": float(self.sig2_ema)}

    @staticmethod
    def from_state(sd: dict) -> "Readout":
        r = Readout(int(sd["D"]), int(sd["k"]), np.array(sd["lam"], np.float64), int(sd["last_used"]))
        iu = np.triu_indices(r.D)
        A = np.zeros((r.D, r.D))
        A[iu] = np.array(sd["A_packed"], np.float64)
        r.A = A + np.triu(A, 1).T
        r.B = np.array(sd["B"], np.float64)
        r.syy, r.n, r.events, r.fail = float(sd["syy"]), float(sd["n"]), int(sd["events"]), int(sd["fail"])
        r.sig2_ema = float(sd["sig2_ema"])
        r.W = np.array(sd["W"], np.float64)               # persisted, never re-solved on load
        r._cf = None
        return r


def weighted_loo(Zv: np.ndarray, Tv: np.ndarray, wv: np.ndarray, A: np.ndarray, B: np.ndarray,
                 lam: np.ndarray) -> np.ndarray:
    """Exact weighted-ridge leave-one-out squared error per validation row (DESIGN §1.3 step 6):
    r_i = (z_i^T W - h_i t_i) / (1 - h_i) - t_i with h_i = w_i z_i^T (A + Lambda)^{-1} z_i (Sherman-Morrison; the row
    is part of (A, B) with weight w_i)."""
    lam2 = lam.copy()
    for _ in range(12):
        try:
            cf = sla.cho_factor(A + np.diag(lam2), lower=True, check_finite=True)
            break
        except (np.linalg.LinAlgError, ValueError):
            lam2 = lam2 * 10.0
    else:
        return np.full(len(Zv), np.inf)
    W = sla.cho_solve(cf, B, check_finite=False)
    G = sla.cho_solve(cf, Zv.T, check_finite=False)
    h = np.clip(wv * np.einsum("ij,ji->i", Zv, G), 0.0, 1.0 - 1e-9)
    pred = (Zv @ W - h[:, None] * Tv) / (1.0 - h)[:, None]
    return np.mean((pred - Tv) ** 2, axis=1)
