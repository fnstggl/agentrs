"""Paper-exact reproductions of Peng, Giampouras & Vidal, "The Ideal Continual Learner: An Agent That Never Forgets",
ICML 2023 (PMLR v202, peng23a; arXiv:2305.00316v2). Equation / proposition numbers are those of the PMLR PDF
(checked against the PDF text and the arXiv LaTeX source).

The paper defines ICL^dagger (Definition 1, Eq. 2):      K_t <- argmin_{w in K_{t-1}} L_t(w; D_t),  K_0 = W.
Under Assumption 1 (shared multitask model: cap_t G_t != {}), K_t = cap_{i<=t} G_i (Prop. 1, sufficiency) and
K_t = argmin_w sum_i alpha_i L_i(w) for any alpha_i > 0 (Prop. 4, ICL^dagger = multitask learner).

------------------------------------------------------------------------------------------------------------------
§3.1.2 Continual linear regression (CLR), paper algorithm (Prop. 5 + its proof in Appendix H):
  loss  (Eq. 6)   L_t(w) = ||X_t w - y_t||_2^2,  X_t in R^{m_t x n} rank-deficient.
  state           (w_hat_t, K_t): a common minimiser and an orthonormal basis of null(X_1) cap ... cap null(X_t);
                  K_t = {w_hat_t + K_t a}.
  t = 1           SVD of X_1: K_1 = right singular vectors of zero singular values, w_hat_1 = pinv(X_1) y_1.
  t > 1  (Eq. 7)  min_{w in K_{t-1}} ||X_t w - y_t||^2
         (Eq. 8)  <=> min_a ||X_t (w_hat_{t-1} + K_{t-1} a) - y_t||^2
                  Xbar_t = X_t K_{t-1};  a_hat = pinv(Xbar_t)(y_t - X_t w_hat_{t-1})   (SVD)
                  w_hat_t = w_hat_{t-1} + K_{t-1} a_hat
                  K_t = K_{t-1} * (orthonormal basis of null(Xbar_t))
  (our K_0 = I_n, w_hat_0 = 0 makes t = 1 the same recursion.)
  OGD (Prop. 6, Eq. 9 / App. C Eq. 21): w+ = w - gamma K_{t-1} K_{t-1}^T h, h = 2 X_t^T (X_t w - y_t);
                  a gradient step on Eq. 8, so from w_hat_{t-1} it converges to the ICL solution.
  Evron et al. 2022 baseline (Fig. 1a): memoryless projection onto G_t (no K): w <- w + pinv(X_t)(y_t - X_t w).
  Example 1 ("Past = Present"): G_1, G_2 parallel and disjoint -> K_2 = K_1 (stuck on task 1).

§3.2.2 Continual matrix factorisation (CMF):
  loss  (Eq. 10)  L_t(U, C) = ||U C - Y_t||_F^2, U^T U = I; equivalently ||U U^T Y_t - Y_t||_F^2 (PCA).
  K_t = orthonormal basis of S_1 + ... + S_t (S_i = range(Y_i)).
  t = 1           K_1 = left singular vectors of Y_1 with non-zero singular values.
  t > 1           Y~_t = (I - K_{t-1} K_{t-1}^T) Y_t;  U_bar = left singular vectors of Y~_t with non-zero s.v.;
                  K_t = [K_{t-1}, U_bar]          (Remark 4: rank(Y~_t) = number of new parameters).
  Dual (App. G, Eq. 33 "Primal = Dual"): B_t basis of cap_i S_i^perp; B_t = B_{t-1} C_bar,
                  C_bar = right singular vectors of Y_t^T B_{t-1} with zero s.v.  (B shrinks while K grows).
  Brand (2002) incremental SVD (App. F, Eq. 31): U_2 = [U_1 Q_2] U_mid — the post-multiplication the paper says
                  erodes orthogonality "over thousands or millions of updates"; reproduced to test that claim.
  Oja (App. F, Eq. 30): U <- orth(U + gamma Y Y^T U) with fixed width r (forgets without replay).

The paper reports NO numerical experiments (theory paper); the experiments in experiments/icl/ test its
propositions numerically.
------------------------------------------------------------------------------------------------------------------
"""
from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np

from .linalg import (Array, complement_right, eps_of, noise_tol, null_basis_svd, orth_error, spectral_norm,
                     threshold)


@dataclasses.dataclass
class TolConfig:
    mode: str = "machine"     # "machine" | "noise" | "relative"
    scale: float = 1.0        # multiplier on the machine threshold
    sigma: float = 0.0        # noise std (noise mode)
    z: float = 3.0            # noise-mode confidence: false-direction prob <= exp(-z^2/2) per update
    rel: float = 0.0          # relative-mode energy threshold
    c_drift: float = 0.0      # drift-aware term: + c_drift * eps * ||A_ref|| * D_t, D_t = sum of accepted step
                              # condition numbers kappa_s = ||X_s|| / s_min_kept(Xbar_s) (first-order bound on the
                              # accumulated basis drift, DERIVATIONS §D3). 0 = paper-literal "zero singular values".

    c_leak: float = 1.0       # noise mode: + c_leak * ||A_ref|| * Theta_t, Theta_t = sum_s tau_noise_s / s_kept_s
                              # (Wedin bound on the accumulated angle error of a basis estimated from noisy data:
                              # signal of an in-span task leaks ||A|| sin(theta) into the residual; DERIVATIONS §N2)

    def tau(self, m: int, p: int, ref_norm: float, dtype, drift: float = 0.0, theta: float = 0.0) -> float:
        base = threshold(self.mode, m, p, ref_norm, dtype, self.scale, self.sigma, self.z, self.rel)
        t = base + self.c_drift * eps_of(dtype) * float(ref_norm) * float(drift)
        if self.mode == "noise":
            t += self.c_leak * float(ref_norm) * float(theta)
        return t

    def noise_part(self, m: int, p: int) -> float:
        return noise_tol(self.sigma, m, p, self.z) if self.mode == "noise" else 0.0


# =====================================================================================================================
# Continual linear regression — null-space (dual) form, paper-exact (Prop. 5)
# =====================================================================================================================
class ICLRegression:
    """ICL^dagger for continual linear regression, state (w_hat_t, K_t) exactly as Prop. 5.

    Multi-output targets Y (m x k) are handled column-wise; the null space K_t is shared by all outputs because it
    depends on the inputs only. `null_method`: "householder" (implicit QR complement, O(n q rho)) or "svd"
    (paper-literal explicit SVD null basis, O(n q^2)). `reorth_every`: re-orthonormalise K by QR every N updates
    (0 = never; measured, not assumed).
    """

    def __init__(self, n: int, k: int = 1, dtype=np.float64, tol: Optional[TolConfig] = None,
                 null_method: str = "householder", reorth_every: int = 0, record: bool = True):
        self.n, self.k, self.dtype = n, k, np.dtype(dtype)
        self.tol = tol or TolConfig()
        self.null_method = null_method
        self.reorth_every = reorth_every
        self.w = np.zeros((n, k), self.dtype)
        self.K = np.eye(n, dtype=self.dtype)
        self.t = 0
        self.record = record
        self.log: list[dict] = []
        self.flops = 0.0
        self.drift = 0.0                                     # D_t = sum_s kappa_s over accepted steps
        self.theta = 0.0                                     # Theta_t (noise mode)

    @property
    def nullity(self) -> int:
        return int(self.K.shape[1])

    @property
    def rank(self) -> int:
        return self.n - self.nullity

    def update(self, X: Array, Y: Array) -> dict:
        X = np.asarray(X, self.dtype)
        Y = np.asarray(Y, self.dtype).reshape(len(X), -1)
        m, q = len(X), self.K.shape[1]
        xn = spectral_norm(X)
        R = Y - X @ self.w                                   # residual of the current task at w_hat_{t-1}
        info = {"t": self.t, "m": m, "q_before": q}
        if q > 0 and m > 0:
            Xb = X @ self.K                                  # Xbar_t = X_t K_{t-1}   (Eq. 8)
            U, s, Vt = np.linalg.svd(Xb, full_matrices=False)
            tau = self.tol.tau(m, q, xn, self.dtype, self.drift, self.theta)
            rho = int((s > tau).sum())
            if rho:
                self.drift += float(xn / s[rho - 1])
                self.theta += self.tol.noise_part(m, q) / float(s[rho - 1])
            a = Vt[:rho].T @ ((U[:, :rho].T @ R) / s[:rho, None]) if rho else np.zeros((q, R.shape[1]), self.dtype)
            self.w = self.w + self.K @ a                     # w_hat_t = w_hat_{t-1} + K_{t-1} a_hat
            if rho:
                if self.null_method == "svd":
                    N, rk2, _ = null_basis_svd(Xb, tau)
                    self.K = self.K @ N.astype(self.dtype)
                else:
                    self.K = complement_right(self.K, Vt[:rho].T)
            info.update(rho=rho, tau=tau, s_max=float(s[0]) if len(s) else 0.0,
                        s_min_kept=float(s[rho - 1]) if rho else float("nan"),
                        s_max_dropped=float(s[rho]) if rho < len(s) else 0.0,
                        kappa_step=float(xn / s[rho - 1]) if rho else 0.0, a_norm=float(np.linalg.norm(a)))
            self.flops += 2.0 * m * self.n * q + 4.0 * m * m * q + 2.0 * self.n * q * R.shape[1] + 4.0 * self.n * q * rho
        else:
            info.update(rho=0, tau=0.0, kappa_step=0.0, a_norm=0.0)
        self.t += 1
        if self.reorth_every and self.t % self.reorth_every == 0 and self.K.shape[1]:
            self.K = np.linalg.qr(self.K)[0]
        if self.record:
            # Assumption-1 certificate for this step: L_t(w_hat_t) - c_t, c_t = unconstrained min of task t.
            Xs = np.asarray(X, np.float64)
            Ux, sx, _ = np.linalg.svd(Xs, full_matrices=False)
            rx = int((sx > threshold("machine", m, self.n, xn, np.float64)).sum())
            Y64 = np.asarray(Y, np.float64)
            c_t = float(np.sum((Y64 - Ux[:, :rx] @ (Ux[:, :rx].T @ Y64)) ** 2))
            L_t = float(np.sum((Xs @ np.asarray(self.w, np.float64) - Y64) ** 2))
            info.update(c_t=c_t, L_t=L_t, gap=L_t - c_t, nullity=self.nullity, task_rank=rx)
            self.log.append(info)
        return info

    def predict(self, X: Array) -> Array:
        return np.asarray(X, self.dtype) @ self.w

    def peek(self, X: Array, Y: Array) -> Array:
        """w_hat that `update(X, Y)` would produce, without changing the state (tentative mid-task predictions)."""
        X = np.asarray(X, self.dtype)
        Y = np.asarray(Y, self.dtype).reshape(len(X), -1)
        q = self.K.shape[1]
        if q == 0 or len(X) == 0:
            return self.w
        Xb = X @ self.K
        U, s, Vt = np.linalg.svd(Xb, full_matrices=False)
        rho = int((s > self.tol.tau(len(X), q, spectral_norm(X), self.dtype, self.drift, self.theta)).sum())
        if not rho:
            return self.w
        return self.w + self.K @ (Vt[:rho].T @ ((U[:, :rho].T @ (Y - X @ self.w)) / s[:rho, None]))

    def state_dict(self) -> dict:
        return {"w": self.w, "K": self.K, "t": self.t, "drift": self.drift, "theta": self.theta}

    def load_state_dict(self, sd: dict) -> None:
        self.w, self.K, self.t = np.asarray(sd["w"], self.dtype).copy(), np.asarray(sd["K"], self.dtype).copy(), int(sd["t"])
        self.drift = float(sd.get("drift", 0.0))
        self.theta = float(sd.get("theta", 0.0))

    def n_floats(self) -> int:
        return int(self.w.size + self.K.size)


# =====================================================================================================================
# Continual linear regression — span (primal) form = rank-driven representation expansion
# =====================================================================================================================
class ICLRegressionSpan:
    """The SAME solution set as ICLRegression, stored through its primal representation (Remark 5 "Grow = Shrink",
    App. G applied to the row spaces of the X_t):

        U_t  (n x r_t): orthonormal basis of rowspace(X_1) + ... + rowspace(X_t)   (= range(K_t)^perp)
        C_t  (r_t x k): coefficients, w_hat_t = U_t C_t  (the min-norm element of K_t)

    Update (derived in results/icl/DERIVATIONS.md §D2): P = (I - U U^T) X_t^T = Q S V^T (thin SVD, rank rho above
    threshold);  U_t = [U_{t-1}, Q_rho];  C_t = [C_{t-1}; S_rho^{-1} V_rho^T (Y_t - X_t w_hat_{t-1})].
    Old coefficients are never touched: ICL^dagger for CLR is literally "append new directions, fit only their
    coefficients" — an expansion method whose width grows by the rank of the genuinely novel part of the input.
    `passes`: 1 = single projection (classical Gram-Schmidt, paper-literal for CMF), 2 = re-projection
    ("twice is enough").
    `anchor="gram"`: additionally accumulate S = sum_t X_t^T X_t (n x n, the ridge statistic) and, after every step
    that accepts new directions, re-anchor U to the eigenvectors of S above c_S n eps ||S|| (C <- U_new^T w). This
    removes the multiplicative out-of-span drift of a sequentially grown basis (REPORT E1b, DERIVATIONS §D3) at the
    price of O(n^2) memory and a squared condition number for rank decisions.
    """

    def __init__(self, n: int, k: int = 1, dtype=np.float64, tol: Optional[TolConfig] = None, passes: int = 2,
                 record: bool = True, anchor: str = "none", c_S: float = 1.0):
        self.n, self.k, self.dtype = n, k, np.dtype(dtype)
        self.tol = tol or TolConfig()
        self.passes = passes
        self.anchor, self.c_S = anchor, c_S
        # S is always accumulated in float64 (mixed precision): in float32 the squared conditioning of S makes the
        # re-anchoring itself unstable (REPORT E1b, float32 rows)
        self.S = np.zeros((n, n), np.float64) if anchor == "gram" else None
        self.rank_disagreements = 0
        self.U = np.zeros((n, 0), self.dtype)
        self.C = np.zeros((0, k), self.dtype)
        self.t = 0
        self.record = record
        self.log: list[dict] = []
        self.flops = 0.0
        self.drift = 0.0
        self.theta = 0.0

    @property
    def rank(self) -> int:
        return int(self.U.shape[1])

    @property
    def nullity(self) -> int:
        return self.n - self.rank

    @property
    def w(self) -> Array:
        return self.U @ self.C

    def update(self, X: Array, Y: Array) -> dict:
        X = np.asarray(X, self.dtype)
        Y = np.asarray(Y, self.dtype).reshape(len(X), -1)
        m = len(X)
        xn = spectral_norm(X)
        R = Y - X @ (self.U @ self.C)
        P = X.T.copy()
        for _ in range(self.passes):
            if self.U.shape[1]:
                P -= self.U @ (self.U.T @ P)
        Q, s, Vt = np.linalg.svd(P, full_matrices=False)
        tau = self.tol.tau(m, self.n - self.rank, xn, self.dtype, self.drift, self.theta)
        rho = int((s > tau).sum()) if self.rank < self.n else 0
        rho = min(rho, self.n - self.rank)
        if rho:
            self.drift += float(xn / s[rho - 1])
            self.theta += self.tol.noise_part(m, self.n - self.rank) / float(s[rho - 1])
            c_new = (Vt[:rho] @ R) / s[:rho, None]
            self.U = np.hstack([self.U, Q[:, :rho]])
            self.C = np.vstack([self.C, c_new])
        if self.S is not None:
            X64 = np.asarray(X, np.float64)
            self.S += X64.T @ X64
            self.flops += 2.0 * m * self.n * self.n
            if rho:
                self._reanchor()
        self.flops += 2.0 * self.passes * 2 * self.n * self.rank * m + 4.0 * self.n * m * m + 2.0 * m * self.n * self.k
        self.t += 1
        info = {"t": self.t - 1, "m": m, "rho": rho, "tau": tau, "rank": self.rank,
                "kappa_step": float(xn / s[rho - 1]) if rho else 0.0,
                "s_max_dropped": float(s[rho]) if rho < len(s) else 0.0}
        if self.record:
            self.log.append(info)
        return info

    def _reanchor(self) -> None:
        lam, V = np.linalg.eigh(self.S)
        tauS = self.c_S * self.n * eps_of(np.float64) * max(float(lam[-1]), 0.0)
        keep = lam > tauS
        Un = V[:, keep][:, ::-1].astype(self.dtype)
        if Un.shape[1] != self.U.shape[1]:
            self.rank_disagreements += 1
        # the basis is now re-derived from S: the sequential drift is replaced by the eigenvector error of S,
        # ~ u lambda_max / lambda_min_kept (Davis-Kahan), expressed in the same units as D_t (DERIVATIONS §D3d)
        # (float64 eigen-error u64*kappa(S) re-expressed in units of eps(dtype), plus the cast to dtype)
        self.drift = (0.5 * float(lam[-1] / lam[keep].min()) * eps_of(np.float64) / eps_of(self.dtype) + 1.0
                      if keep.any() else 0.0)
        w = np.asarray(self.U, np.float64) @ np.asarray(self.C, np.float64)
        self.U = np.ascontiguousarray(Un)
        self.C = (np.asarray(Un, np.float64).T @ w).astype(self.dtype)
        self.flops += 10.0 * self.n ** 3

    def predict(self, X: Array) -> Array:
        Xd = np.asarray(X, self.dtype)
        return (Xd @ self.U) @ self.C

    def peek(self, X: Array, Y: Array) -> Array:
        """w_hat that `update(X, Y)` would produce, without changing the state."""
        X = np.asarray(X, self.dtype)
        Y = np.asarray(Y, self.dtype).reshape(len(X), -1)
        w = self.U @ self.C
        if self.rank >= self.n or len(X) == 0:
            return w
        P = X.T.copy()
        for _ in range(self.passes):
            if self.U.shape[1]:
                P -= self.U @ (self.U.T @ P)
        Q, s, Vt = np.linalg.svd(P, full_matrices=False)
        tau = self.tol.tau(len(X), self.n - self.rank, spectral_norm(X), self.dtype, self.drift, self.theta)
        rho = min(int((s > tau).sum()), self.n - self.rank)
        if not rho:
            return w
        return w + Q[:, :rho] @ ((Vt[:rho] @ (Y - X @ w)) / s[:rho, None])

    def state_dict(self) -> dict:
        sd = {"U": self.U, "C": self.C, "t": self.t, "drift": self.drift, "theta": self.theta}
        if self.S is not None:
            sd["S"] = self.S
        return sd

    def load_state_dict(self, sd: dict) -> None:
        self.U = np.asarray(sd["U"], self.dtype).copy()
        self.C = np.asarray(sd["C"], self.dtype).copy()
        if "S" in sd:
            self.S = np.asarray(sd["S"], np.float64).copy()
        self.t = int(sd["t"])
        self.drift = float(sd.get("drift", 0.0))
        self.theta = float(sd.get("theta", 0.0))

    def n_floats(self) -> int:
        return int(self.U.size + self.C.size + (self.S.size if self.S is not None else 0))


# =====================================================================================================================
# Baselines from the paper's discussion
# =====================================================================================================================
def ogd_task(w0: Array, K: Array, X: Array, Y: Array, iters: int, step: Optional[float] = None,
             ref: Optional[Array] = None) -> tuple[Array, list[float]]:
    """OGD for CLR (Prop. 6, Eq. 9 = App. C Eq. 21): w <- w - gamma K K^T h, h = 2 X^T (X w - y).
    gamma = 1 / (2 ||X K||_2^2) (the 1/L step for the a-parameterisation). Returns the iterate and the distance to
    `ref` (the ICL^dagger solution) along the way."""
    w = np.array(w0, np.float64, copy=True)
    K = np.asarray(K, np.float64)
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64).reshape(len(X), -1)
    L = 2.0 * spectral_norm(X @ K) ** 2
    g = step if step is not None else (1.0 / L if L > 0 else 0.0)
    dist = []
    for _ in range(iters):
        h = 2.0 * X.T @ (X @ w - Y)
        w = w - g * (K @ (K.T @ h))
        if ref is not None:
            dist.append(float(np.linalg.norm(w - ref) / max(np.linalg.norm(ref), 1e-300)))
    return w, dist


class EvronProjection:
    """Memoryless sequential projection onto G_t (Evron et al. 2022 as described in Peng et al. §3.1.1, Fig. 1a):
    w <- w + pinv(X_t)(y_t - X_t w): the closest point of G_t to the current estimate. Stores only w."""

    def __init__(self, n: int, k: int = 1, dtype=np.float64):
        self.w = np.zeros((n, k), dtype)
        self.dtype = np.dtype(dtype)

    def update(self, X: Array, Y: Array) -> None:
        X = np.asarray(X, self.dtype)
        Y = np.asarray(Y, self.dtype).reshape(len(X), -1)
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        tau = threshold("machine", X.shape[0], X.shape[1], s[0] if len(s) else 0.0, self.dtype)
        rk = int((s > tau).sum())
        R = Y - X @ self.w
        self.w = self.w + Vt[:rk].T @ ((U[:, :rk].T @ R) / s[:rk, None])

    def predict(self, X: Array) -> Array:
        return np.asarray(X, self.dtype) @ self.w


# =====================================================================================================================
# Continual matrix factorisation (§3.2.2) and its dual (App. G)
# =====================================================================================================================
class ICLMatrixFactorization:
    """K_t: orthonormal basis of S_1 + ... + S_t, grown by the rank of the projected residual (Remark 4).
    passes=1 is the paper-literal single projection Y~ = (I - K K^T) Y; passes=2 re-projects once more."""

    def __init__(self, n: int, dtype=np.float64, tol: Optional[TolConfig] = None, passes: int = 1,
                 record: bool = True):
        self.n, self.dtype = n, np.dtype(dtype)
        self.tol = tol or TolConfig()
        self.passes = passes
        self.K = np.zeros((n, 0), self.dtype)
        self.t = 0
        self.record = record
        self.log: list[dict] = []
        self.drift = 0.0
        self.theta = 0.0

    @property
    def rank(self) -> int:
        return int(self.K.shape[1])

    def update(self, Y: Array) -> dict:
        Y = np.asarray(Y, self.dtype)
        m = Y.shape[1]
        yn = spectral_norm(Y)
        Yr = Y.copy()
        for _ in range(self.passes):
            if self.K.shape[1]:
                Yr -= self.K @ (self.K.T @ Yr)
        U, s, _ = np.linalg.svd(Yr, full_matrices=False)
        tau = self.tol.tau(self.n, m, yn, self.dtype, self.drift, self.theta)
        rho = min(int((s > tau).sum()), self.n - self.rank)
        if rho:
            self.drift += float(yn / s[rho - 1])
            self.theta += self.tol.noise_part(self.n - self.rank, m) / float(s[rho - 1])
            self.K = np.hstack([self.K, U[:, :rho]])
        self.t += 1
        info = {"t": self.t - 1, "rho": rho, "rank": self.rank, "tau": tau,
                "s_kept_min": float(s[rho - 1]) if rho else float("nan"),
                "s_dropped_max": float(s[rho]) if rho < len(s) else 0.0}
        if self.record:
            self.log.append(info)
        return info

    def residual(self, Y: Array) -> float:
        """Relative reconstruction error ||(I - K K^T) Y||_F / ||Y||_F (0 = task i fully retained)."""
        Y64 = np.asarray(Y, np.float64)
        K64 = np.asarray(self.K, np.float64)
        R = Y64 - K64 @ (K64.T @ Y64) if K64.shape[1] else Y64
        return float(np.linalg.norm(R) / max(np.linalg.norm(Y64), 1e-300))

    def n_floats(self) -> int:
        return int(self.K.size)


class DualCPCA:
    """App. G: B_t orthonormal basis of cap_i S_i^perp; B_t = B_{t-1} C_bar with C_bar = right singular vectors of
    Y_t^T B_{t-1} for zero singular values. Shrinks; memory n*(n - r)."""

    def __init__(self, n: int, dtype=np.float64, tol: Optional[TolConfig] = None):
        self.n, self.dtype = n, np.dtype(dtype)
        self.tol = tol or TolConfig()
        self.B = np.eye(n, dtype=self.dtype)
        self.t = 0
        self.drift = 0.0
        self.theta = 0.0

    def update(self, Y: Array) -> int:
        Y = np.asarray(Y, self.dtype)
        if self.B.shape[1] == 0:
            self.t += 1
            return 0
        A = Y.T @ self.B                                      # m x q
        _, s, Vt = np.linalg.svd(A, full_matrices=False)
        yn = spectral_norm(Y)
        tau = self.tol.tau(Y.shape[1], self.B.shape[1], yn, self.dtype, self.drift, self.theta)
        rho = int((s > tau).sum())
        if rho:
            self.drift += float(yn / s[rho - 1])
            self.theta += self.tol.noise_part(Y.shape[1], self.B.shape[1]) / float(s[rho - 1])
            self.B = complement_right(self.B, Vt[:rho].T)
        self.t += 1
        return rho

    @property
    def rank(self) -> int:
        return self.n - int(self.B.shape[1])


class BrandISVD:
    """Brand (2002) incremental SVD as reviewed in App. F (Eq. 31): only U and the singular values are kept (V is
    not needed for the subspace). U_new = [U Q_2] U_mid — orthogonality is NOT re-imposed (paper's concern)."""

    def __init__(self, n: int, dtype=np.float64, tol: Optional[TolConfig] = None):
        self.n, self.dtype = n, np.dtype(dtype)
        self.tol = tol or TolConfig()
        self.U = np.zeros((n, 0), self.dtype)
        self.S = np.zeros(0, self.dtype)

    def update(self, Y: Array) -> None:
        Y = np.asarray(Y, self.dtype)
        r, m = self.U.shape[1], Y.shape[1]
        L = self.U.T @ Y                                       # r x m
        H = Y - self.U @ L
        Q2, R2 = np.linalg.qr(H)                               # n x m, m x m
        M = np.zeros((r + m, r + m), self.dtype)
        M[:r, :r] = np.diag(self.S)
        M[:r, r:] = L
        M[r:, r:] = R2
        Um, Sm, _ = np.linalg.svd(M)
        tau = self.tol.tau(self.n, r + m, float(Sm[0]) if len(Sm) else 0.0, self.dtype)
        rk = min(int((Sm > tau).sum()), self.n)
        self.U = np.hstack([self.U, Q2]) @ Um[:, :rk]          # Eq. 31 post-multiplication
        self.S = Sm[:rk]

    @property
    def rank(self) -> int:
        return int(self.U.shape[1])


def oja_step(U: Array, Y: Array, gamma: float) -> Array:
    """App. F Eq. 30: U <- orth(U + gamma Y Y^T U)."""
    return np.linalg.qr(U + gamma * (Y @ (Y.T @ U)))[0]
