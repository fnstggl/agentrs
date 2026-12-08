"""The paper's Relaxed Continual Learner^dagger (Peng et al. 2023, Definition 3, Eq. 16) for linear regression on
fixed features, as a clr Learner:

    w_bar_t = argmin_w L_t(w)  s.t.  L_i(w) <= c_i + eps_i   (i < t),        L_i(w) = ||Z_i w - Y_i||_F^2,
                                                                            c_i = min_w L_i(w).

The paper's slack is the uniform-convergence term zeta(m_i, delta/t) (Assumption 3), an O(.) quantity with unknown
constants. For realizable linear-Gaussian tasks (Y_i = Z_i W* + E_i, E_i iid N(0, sigma^2), Z_i independent of E_i)
we use an EXACT finite-sample slack instead (DERIVATIONS §D4):

    L_i(W*) - c_i = ||P_{Z_i} E_i||_F^2 ~ sigma^2 chi^2(rho_i k),     rho_i = rank(Z_i),
    eps_i = sigma^2 (rho_i k + 2 sqrt(rho_i k x_i) + 2 x_i),  x_i = log(i (i + 1) / delta)

(Laurent-Massart chi^2 upper tail + an anytime union bound sum_i delta / (i (i+1)) <= delta), so W* is feasible for
every constraint simultaneously with probability >= 1 - delta, i.e. the relaxed program is feasible and every
returned w_bar_t satisfies the per-task guarantee L_i(w_bar_t) - c_i <= eps_i for ALL past tasks i (checked exactly).

Solver: concave dual  g(mu) = min_w L_t(w) + lam0 ||w||^2 + sum_i mu_i (L_i(w) - c_i - eps_i),  mu >= 0, maximised
with L-BFGS-B (closed-form inner minimiser). If the dual is unbounded (the relaxed intersection is EMPTY: conflicting
tasks or under-estimated noise) all slacks are inflated by x2 until feasible; the inflation factor is recorded — an
explicit, reported amount of permitted forgetting instead of a silent failure.

Storage: one (d+k) x (d+k) Gram matrix per task — grows LINEARLY in the number of tasks (a per-task guarantee needs
per-task constraints; the aggregate constraint sum_i L_i <= sum_i c_i + eps is O(d^2) and is what cumulative ridge
optimises).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import linalg as sla
from scipy import optimize

from ..core import Array, BaseLearner
from .encoders import encoder_from_config, encoder_param_count
from .learners import _targets, array_bytes


def chi2_slack(sigma: float, dof: int, i: int, delta: float) -> float:
    x = np.log(i * (i + 1) / delta)
    return float(sigma ** 2 * (dof + 2.0 * np.sqrt(dof * x) + 2.0 * x))


class RelaxedICLLearner(BaseLearner):
    def __init__(self, fmap, out_dim: int, sigma: float, delta: float = 0.05, eps_scale: float = 1.0,
                 lam0: float = 1e-8, classification: bool = False, max_inflate: int = 40, margin: float = 0.98,
                 name: Optional[str] = None):
        super().__init__()
        self.fmap, self.out_dim, self.sigma, self.delta = fmap, out_dim, float(sigma), float(delta)
        self.eps_scale, self.lam0, self.classification, self.max_inflate = eps_scale, lam0, classification, max_inflate
        self.margin = margin          # the solver targets margin * eps so that its tolerance cannot breach eps
        d, k = fmap.dim, out_dim
        self.G = np.zeros((0, d + k, d + k))          # per-task Gram matrices of [Z_i, Y_i]
        self.c = np.zeros(0)
        self.eps = np.zeros(0)
        self.w = np.zeros((d, k))
        self.mu = np.zeros(0)
        self.inflation: list[float] = []
        self.max_violation: list[float] = []
        self._bx: list[Array] = []
        self._by: list[Array] = []
        self._cache: Optional[tuple[int, Array, Array, float]] = None
        self.name = name or f"relaxed-icl[{getattr(fmap, 'kind', 'enc')}{d},sigma={sigma},delta={delta}]"

    # ------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _losses(Gs: Array, w: Array) -> Array:
        Wt = np.vstack([w, -np.eye(w.shape[1])])
        return np.einsum("ab,iac,cb->i", Wt, Gs, Wt)

    def _solve(self, Gt: Array) -> tuple[Array, Array, float]:
        d = self.fmap.dim
        At, Bt = Gt[:d, :d], Gt[:d, d:]
        lam0 = self.lam0 * max(1.0, float(np.trace(At)) / d)
        I = np.eye(d)
        n_old = len(self.c)
        if n_old == 0:
            w = sla.solve(At + lam0 * I, Bt, assume_a="pos")
            return w, np.zeros(0), 1.0
        A_i, B_i = self.G[:, :d, :d], self.G[:, :d, d:]
        mu0 = np.concatenate([self.mu, [0.0]])[:n_old] if len(self.mu) else np.zeros(n_old)
        factor = 1.0
        for _ in range(self.max_inflate):
            rhs_c = self.c + self.margin * factor * self.eps

            def neg_dual(mu):
                A = At + lam0 * I + np.tensordot(mu, A_i, 1)
                B = Bt + np.tensordot(mu, B_i, 1)
                try:
                    cf = sla.cho_factor(A, lower=True, check_finite=False)
                except np.linalg.LinAlgError:
                    return 1e300, np.zeros_like(mu)
                w = sla.cho_solve(cf, B, check_finite=False)
                Li = self._losses(self.G, w)
                Wt = np.vstack([w, -np.eye(w.shape[1])])
                Lt = float(np.einsum("ab,ac,cb->", Wt, Gt, Wt))
                g = Lt + lam0 * float(np.sum(w * w)) + float(mu @ (Li - rhs_c))
                return -g, -(Li - rhs_c)

            res = optimize.minimize(neg_dual, mu0, jac=True, method="L-BFGS-B",
                                    bounds=[(0.0, None)] * n_old,
                                    options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-12})
            mu = res.x
            A = At + lam0 * I + np.tensordot(mu, A_i, 1)
            B = Bt + np.tensordot(mu, B_i, 1)
            w = sla.solve(A, B, assume_a="pos")
            Li = self._losses(self.G, w)
            viol = float(np.max((Li - self.c - factor * self.eps) / np.maximum(factor * self.eps, 1e-300)))
            unbounded = (not np.isfinite(res.fun)) or float(np.max(mu, initial=0.0)) > 1e10 or viol > 0.0
            if not unbounded:
                return w, mu, factor
            factor *= 2.0
            mu0 = np.zeros(n_old)
        return w, mu, factor

    # ------------------------------------------------------------------------------------------------------------
    def _task_gram(self) -> tuple[Array, Array, Array]:
        Z = np.vstack(self._bx)
        Y = np.vstack(self._by)
        M = np.hstack([Z, Y])
        return M.T @ M, Z, Y

    def _tentative(self) -> tuple[Array, Array, float]:
        n = int(sum(len(b) for b in self._bx))
        if self._cache is not None and self._cache[0] == n:
            return self._cache[1], self._cache[2], self._cache[3]
        Gt, _, _ = self._task_gram()
        w, mu, f = self._solve(Gt)
        self._cache = (n, w, mu, f)
        return w, mu, f

    def observe(self, x, y, task_id=None):
        self._bx.append(self.fmap(x))
        self._by.append(_targets(y, self.out_dim, self.classification))
        self.n_observed += len(x)

    def end_task(self, task_id=None):
        if not self._bx:
            return
        w, mu, f = self._tentative()
        Gt, Z, Y = self._task_gram()
        # record the guarantee check on all past constraints (before adding task t)
        if len(self.c):
            Li = self._losses(self.G, w)
            self.max_violation.append(float(np.max((Li - self.c) / (f * self.eps)) - 1.0))
        self.inflation.append(f)
        self.w, self.mu = w, mu
        # store task t's constraint
        U, s, _ = np.linalg.svd(Z, full_matrices=False)
        rk = int((s > max(Z.shape) * np.finfo(float).eps * (s[0] if len(s) else 0)).sum())
        c_t = float(np.sum((Y - U[:, :rk] @ (U[:, :rk].T @ Y)) ** 2))
        i = len(self.c) + 1
        eps_t = self.eps_scale * chi2_slack(self.sigma, rk * self.out_dim, i, self.delta)
        self.G = np.concatenate([self.G, Gt[None]], axis=0)
        self.c = np.append(self.c, c_t)
        self.eps = np.append(self.eps, eps_t)
        self._bx, self._by, self._cache = [], [], None

    def predict(self, x, task_id=None):
        w = self._tentative()[0] if self._bx else self.w
        return self.fmap(x) @ w

    def guarantee_report(self) -> dict:
        """Exact check of the per-task guarantee for the current w: (L_i(w) - c_i) / eps_i for every stored task."""
        if not len(self.c):
            return {"n": 0}
        ratio = (self._losses(self.G, self.w) - self.c) / self.eps
        return {"n": int(len(ratio)), "max_ratio": float(ratio.max()), "mean_ratio": float(ratio.mean()),
                "inflation_max": float(max(self.inflation)) if self.inflation else 1.0}

    def state_dict(self) -> dict:
        return {"fmap": self.fmap.config(), "G": self.G, "c": self.c, "eps": self.eps, "w": self.w, "mu": self.mu}

    def load_state_dict(self, sd: dict) -> None:
        self.fmap = encoder_from_config(sd["fmap"])
        for k in ("G", "c", "eps", "w", "mu"):
            setattr(self, k, np.asarray(sd[k]).copy())

    def resources(self) -> dict:
        d, k = self.fmap.dim, self.out_dim
        return {"n_params_total": d * k + encoder_param_count(self.fmap), "n_params_active": d * k,
                "persistent_bytes": array_bytes(self.state_dict()), "stored_samples": int(sum(len(b) for b in self._bx)),
                "train_flops": 0.0, "n_constraints": int(len(self.c)),
                "notes": "per-task Gram matrices: storage grows linearly with the number of tasks"}
