"""Numerical primitives for the Ideal Continual Learner (ICL) implementations.

Everything that decides a RANK lives here, because rank decisions are where an "exact" set-intersection learner
stops being exact in floating point (Peng et al. 2023, footnote 3: extreme singular vectors are only computed
approximately). Two threshold families:

* machine threshold  tau = c * max(m, p) * eps(dtype) * ||A_ref||_2
      the numpy/LAPACK `matrix_rank` convention, BUT measured against the norm of the UNPROJECTED data A_ref
      (X_t, Y_t), not against the projected matrix (X_t K_{t-1}, (I-KK^T) Y_t): when new data lies in the span of
      old data the projected matrix is pure rounding noise of size ~ u ||A_ref||, and a threshold relative to its
      own norm would turn that noise into spurious constraints / spurious new basis vectors.
* noise threshold    tau = sigma * (sqrt(m) + sqrt(p) + z)
      for additive i.i.d. N(0, sigma^2) noise on an m x p block the largest singular value exceeds this with
      probability <= exp(-z^2 / 2) (Gordon's bound E s_max <= sqrt(m)+sqrt(p) plus Gaussian concentration of the
      1-Lipschitz map G -> s_max(G); standard result, derivation in results/icl/DERIVATIONS.md §N1). Singular values
      above tau are attributed to genuinely new directions ("rank-driven expansion"), below it to noise.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import linalg as sla

Array = np.ndarray


def eps_of(dtype) -> float:
    return float(np.finfo(dtype).eps)


def unit_roundoff(dtype) -> float:
    return 0.5 * eps_of(dtype)


def spectral_norm(A: Array) -> float:
    if A.size == 0:
        return 0.0
    return float(np.linalg.norm(np.asarray(A, np.float64), 2))


def machine_tol(m: int, p: int, ref_norm: float, dtype, scale: float = 1.0) -> float:
    return float(scale) * max(m, p, 1) * eps_of(dtype) * float(ref_norm)


def noise_tol(sigma: float, m: int, p: int, z: float = 3.0) -> float:
    return float(sigma) * (np.sqrt(m) + np.sqrt(p) + float(z))


def threshold(mode: str, m: int, p: int, ref_norm: float, dtype, scale: float = 1.0, sigma: float = 0.0,
              z: float = 3.0, rel: float = 0.0) -> float:
    """mode: "machine" | "noise" (noise threshold, never below the machine threshold) | "relative" (rel*||A_ref||,
    a GPM-style energy threshold used for the bounded-forgetting relaxation)."""
    t_mach = machine_tol(m, p, ref_norm, dtype, scale)
    if mode == "machine":
        return t_mach
    if mode == "noise":
        return max(t_mach, noise_tol(sigma, m, p, z))
    if mode == "relative":
        return max(t_mach, float(rel) * float(ref_norm))
    raise ValueError(mode)


def complement_right(K: Array, Vr: Array) -> Array:
    """Return K @ N where N (q x (q-rho)) is an orthonormal basis of span(Vr)^perp in R^q (Vr: q x rho, orthonormal).

    Implemented with the Householder QR of Vr applied implicitly from the right (LAPACK ?ormqr): cost O(n q rho)
    instead of O(n q^2) for forming N explicitly. Mathematically identical to "left-multiply an orthonormal basis of
    null(X_t K_{t-1}) by K_{t-1}" (proof of Prop. 5 in Peng et al. 2023), because span(Vr)^perp = null(X_t K_{t-1})
    when Vr holds the right singular vectors of the non-negligible singular values.
    """
    q, rho = Vr.shape
    if rho == 0:
        return K
    if rho >= q:
        return K[:, :0]
    dt = K.dtype
    (qr, tau), _ = sla.qr(np.asarray(Vr, dt), mode="raw")   # Householder reflectors H_1..H_rho of Vr
    ormqr = sla.lapack.dormqr if dt == np.float64 else sla.lapack.sormqr
    C = np.asfortranarray(K.copy())
    lwork = max(1, C.shape[0]) * 64
    out, _, info = ormqr("R", "N", qr, tau, C, lwork)
    if info != 0:  # pragma: no cover
        raise RuntimeError(f"ormqr failed: info={info}")
    return np.ascontiguousarray(out[:, rho:])


def null_basis_svd(A: Array, tol: float) -> tuple[Array, int, Array]:
    """Explicit SVD null-space basis (paper-literal): columns of V for singular values <= tol. Returns (N, rank, s)."""
    m, p = A.shape
    if m == 0:
        return np.eye(p, dtype=A.dtype), 0, np.zeros(0, A.dtype)
    _, s, Vt = np.linalg.svd(A, full_matrices=True)
    rk = int((s > tol).sum())
    return Vt[rk:].T.copy(), rk, s


def orth_error(Q: Array) -> float:
    """||Q^T Q - I||_2 (loss of orthonormality)."""
    if Q.size == 0 or Q.shape[1] == 0:
        return 0.0
    G = np.asarray(Q, np.float64).T @ np.asarray(Q, np.float64)
    return float(np.linalg.norm(G - np.eye(G.shape[0]), 2))


def subspace_sin(A: Array, B: Array) -> float:
    """sin of the largest principal angle between span(A) and span(B) (orthonormal columns). Returns 1.0 when the
    dimensions differ (the subspaces cannot coincide)."""
    a = 0 if A is None else A.shape[1]
    b = 0 if B is None else B.shape[1]
    if a != b:
        return 1.0
    if a == 0:
        return 0.0
    A64, B64 = np.asarray(A, np.float64), np.asarray(B, np.float64)
    # ||(I - A A^T) B||_2 = sin(theta_max) for equal-dimensional subspaces
    R = B64 - A64 @ (A64.T @ B64)
    return float(min(1.0, np.linalg.norm(R, 2)))


def orth_basis(A: Array, tol: float) -> Array:
    """Orthonormal basis of range(A) by SVD with an absolute threshold."""
    if A.size == 0:
        return np.zeros((A.shape[0], 0), A.dtype)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, : int((s > tol).sum())].copy()


def pinv_solve(A: Array, B: Array, tol: float) -> tuple[Array, int, Array]:
    """Minimum-norm least-squares solution of A X = B with singular values <= tol treated as zero."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    rk = int((s > tol).sum())
    X = Vt[:rk].T @ ((U[:, :rk].T @ B) / s[:rk, None])
    return X, rk, s


def joint_minnorm(Xs: list[Array], Ys: list[Array], tol_scale: float = 1.0) -> dict:
    """Reference: cumulative joint optimisation from scratch, float64 SVD of the stacked data.

    Under the shared-multitask-model assumption the ICL solution set K_t equals the joint least-squares solution set
    {w : X_{1:t} w = y_{1:t}} = pinv(X_{1:t}) y_{1:t} + null(X_{1:t}); this returns the min-norm element and the
    null-space basis (threshold: numpy matrix_rank convention on the stacked matrix)."""
    X = np.vstack([np.asarray(x, np.float64) for x in Xs])
    Y = np.vstack([np.asarray(y, np.float64).reshape(len(x), -1) for x, y in zip(Xs, Ys)])
    U, s, Vt = np.linalg.svd(X, full_matrices=X.shape[0] < X.shape[1])   # full V only needed when m < n
    tol = machine_tol(X.shape[0], X.shape[1], s[0] if len(s) else 0.0, np.float64, tol_scale)
    rk = int((s > tol).sum())
    W = Vt[:rk].T @ ((U[:, :rk].T @ Y) / s[:rk, None])
    return {"W": W, "K": Vt[rk:].T.copy(), "V": Vt[:rk].T.copy(), "rank": rk, "s": s,
            "kappa": float(s[0] / s[rk - 1]) if rk else 1.0,
            "resid": float(np.linalg.norm(X @ W - Y))}
