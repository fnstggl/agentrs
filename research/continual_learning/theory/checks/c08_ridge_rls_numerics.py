"""Checks for Thm 4.1 (incremental sufficient statistics == joint ridge, RLS recursion == joint ridge),
Prop 4.7 (forward error ~ kappa(A) * u for backward-stable solvers) and the comparison of
(i) accumulate (A,B) + Cholesky solve, (ii) naive inverse (Sherman-Morrison) RLS, (iii) Cholesky rank-1
update of the factor, (iv) QR / square-root (Givens) update, in float64 and float32; long-horizon
float32 accumulation (naive vs Kahan-compensated); discounted RLS: discounting the prior makes A singular
in unexcited directions (covariance wind-up) whereas an undiscounted prior keeps it bounded."""
import time
import numpy as np
import mpmath as mp
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from common import check, info, finish, rng

mp.mp.prec = 256


def exact_ridge(Z, Y, lam):
    """exact (256-bit) joint ridge solution for float64 data"""
    d, k = Z.shape[1], Y.shape[1]
    A = mp.matrix(d, d); B = mp.matrix(d, k)
    Zm = [[mp.mpf(float(v)) for v in row] for row in Z]
    Ym = [[mp.mpf(float(v)) for v in row] for row in Y]
    for i in range(d):
        for j in range(i, d):
            s = mp.fsum(Zm[n][i] * Zm[n][j] for n in range(len(Zm)))
            A[i, j] = s + (mp.mpf(lam) if i == j else 0); A[j, i] = A[i, j]
        for j in range(k):
            B[i, j] = mp.fsum(Zm[n][i] * Ym[n][j] for n in range(len(Zm)))
    cols = [mp.lu_solve(A, mp.matrix([B[i, j] for i in range(d)])) for j in range(k)]
    return np.array([[float(cols[j][i]) for j in range(k)] for i in range(d)]), A


def m_stats(Z, Y, lam, dt):
    d = Z.shape[1]; A = (lam * np.eye(d)).astype(dt); B = np.zeros((d, Y.shape[1]), dt)
    for z, y in zip(Z.astype(dt), Y.astype(dt)):
        A += np.outer(z, z); B += np.outer(z, y)
    return cho_solve(cho_factor(A), B)


def m_rls(Z, Y, lam, dt):
    d = Z.shape[1]; P = (np.eye(d) / lam).astype(dt); W = np.zeros((d, Y.shape[1]), dt)
    for z, y in zip(Z.astype(dt), Y.astype(dt)):
        Pz = P @ z; g = Pz / (dt(1) + z @ Pz)
        W += np.outer(g, y - z @ W); P -= np.outer(g, Pz)
    return W


def cholupdate(L, x):
    x = x.copy(); n = len(x)
    for k in range(n):
        r = np.hypot(L[k, k], x[k]); c = r / L[k, k]; s = x[k] / L[k, k]; L[k, k] = r
        if k + 1 < n:
            L[k + 1:, k] = (L[k + 1:, k] + s * x[k + 1:]) / c
            x[k + 1:] = c * x[k + 1:] - s * L[k + 1:, k]
    return L


def m_cholup(Z, Y, lam, dt):
    d = Z.shape[1]; L = (np.sqrt(lam) * np.eye(d)).astype(dt); B = np.zeros((d, Y.shape[1]), dt)
    for z, y in zip(Z.astype(dt), Y.astype(dt)):
        L = cholupdate(L, z); B += np.outer(z, y)
    t = solve_triangular(L, B, lower=True)
    return solve_triangular(L.T, t, lower=False)


def m_qr(Z, Y, lam, dt, rho=1.0):
    d, k = Z.shape[1], Y.shape[1]
    R = np.zeros((d, d + k), dt); R[:, :d] = np.sqrt(lam) * np.eye(d)
    for z, y in zip(Z.astype(dt), Y.astype(dt)):
        if rho != 1.0:
            R *= dt(np.sqrt(rho))
        v = np.concatenate([z, y])
        for j in range(d):
            r = np.hypot(R[j, j], v[j])
            if r == 0:
                continue
            c, s = R[j, j] / r, v[j] / r
            Rj = R[j, j:].copy(); vj = v[j:].copy()
            R[j, j:] = c * Rj + s * vj; v[j:] = -s * Rj + c * vj
    return solve_triangular(R[:, :d], R[:, d:], lower=False)


methods = {"stats+chol": m_stats, "naiveRLS": m_rls, "chol-rank1": m_cholup, "QR-sqrt": m_qr}
R = rng(8)

# ---- A. equivalence, well conditioned
N, d, k, lam = 1500, 12, 2, 1.0
Z = R.normal(size=(N, d)); Wt = R.normal(size=(d, k)); Y = Z @ Wt + 0.1 * R.normal(size=(N, k))
W_ex, A_ex = exact_ridge(Z, Y, lam)
Wj = np.linalg.solve(lam * np.eye(d) + Z.T @ Z, Z.T @ Y)
info(f"cond(A) = {np.linalg.cond(lam*np.eye(d)+Z.T@Z):.2e}")
okA = True
for name, fn in methods.items():
    e = np.abs(fn(Z, Y, lam, np.float64) - W_ex).max() / np.abs(W_ex).max()
    okA &= e < 1e-12
    info(f"float64 {name}: rel err vs exact joint ridge = {e:.2e}")
check("T4.1", "incremental (stats / RLS / chol-update / QR) == exact joint ridge, float64, well-conditioned",
      "see INFO", "all rel err < 1e-12", okA)
# order invariance
perm = R.permutation(N)
e = np.abs(m_stats(Z[perm], Y[perm], lam, np.float64) - W_ex).max() / np.abs(W_ex).max()
check("T4.1b", "result independent of presentation order (stats+chol, permuted stream)", float(e), "< 1e-12", e < 1e-12)

# ---- B. conditioning sweep, float64 and float32
rows = []
for s in [1, 2, 3, 4, 5]:     # feature scales 10^0 .. 10^-s  -> kappa ~ 10^(2s)
    scale = np.logspace(0, -s, d)
    Zc = R.normal(size=(800, d)) * scale
    Yc = Zc @ R.normal(size=(d, k)) / scale.mean() + 0.01 * R.normal(size=(800, k))
    lamc = 1e-12
    W_ex, _ = exact_ridge(Zc, Yc, lamc)
    kap = np.linalg.cond(lamc * np.eye(d) + Zc.T @ Zc)
    row = {"kappa": kap}
    for dt in [np.float64, np.float32]:
        for name, fn in methods.items():
            with np.errstate(all="ignore"):
                try:
                    W = fn(Zc, Yc, lamc, dt).astype(np.float64)
                    row[(name, dt.__name__)] = np.abs(W - W_ex).max() / np.abs(W_ex).max()
                except Exception:
                    row[(name, dt.__name__)] = np.inf
    rows.append(row)
    info(f"kappa={kap:.1e}: " + ", ".join(f"{n}/{t[5:]}={row[(n, t)]:.1e}" for n in methods for t in ["float64", "float32"]))
u64, u32 = 2.0 ** -53, 2.0 ** -24
okB = all(r[(n, "float64")] <= 100 * r["kappa"] * u64 * d for r in rows for n in ["stats+chol", "chol-rank1", "QR-sqrt"])
check("P4.7", "backward-stable methods: rel err <= c*d*kappa*u (c=100), float64, kappa up to ~1e10", "see INFO", "all", okB)
worst_rls = max(r[("naiveRLS", "float32")] / max(r[("QR-sqrt", "float32")], 1e-300) for r in rows)
check("P4.8", "float32: naive inverse RLS error vs QR/square-root error, worst ratio over sweep", float(worst_rls),
      "> 10 (naive RLS markedly less accurate)", worst_rls > 10)

# ---- C. long horizon float32 accumulation of A (N up to 1e6)
d2 = 8; Nl = 1_000_000
Zl = R.normal(size=(Nl, d2)).astype(np.float32)
A32 = np.zeros((d2, d2), np.float32); A64 = np.zeros((d2, d2)); Ak = np.zeros((d2, d2), np.float32); comp = np.zeros_like(Ak)
marks = {1_000, 10_000, 100_000, 1_000_000}; out = []
t0 = time.time()
for n in range(Nl):
    z = Zl[n]; zz = np.outer(z, z)
    A32 += zz; A64 += zz.astype(np.float64)
    yk = zz - comp; tk = Ak + yk; comp = (tk - Ak) - yk; Ak = tk       # Kahan
    if n + 1 in marks:
        e32 = np.abs(A32 - A64).max() / np.abs(A64).max(); ek = np.abs(Ak - A64).max() / np.abs(A64).max()
        out.append((n + 1, e32, ek))
info(f"long-horizon loop {time.time()-t0:.1f}s; (N, naive f32 rel err, Kahan f32 rel err): "
     + ", ".join(f"({a:.0e},{b:.1e},{c:.1e})" for a, b, c in out))
check("P4.9", "float32 naive accumulation error grows with N; Kahan stays ~u32", f"naive {out[-1][1]:.1e}, Kahan {out[-1][2]:.1e} at N=1e6",
      "naive > 10x Kahan and Kahan < 1e-6", out[-1][1] > 10 * out[-1][2] and out[-1][2] < 1e-6)
check("P4.9b", "float32 naive error bound gamma_N-style: rel err <= N*u32", float(out[-1][1]), f"<= {Nl*u32:.2f}",
      out[-1][1] <= Nl * u32)

# ---- D. discounted RLS: discounted prior -> wind-up; undiscounted prior -> bounded
rho, T = 0.98, 3000
dd = 6; basis = np.linalg.qr(R.normal(size=(dd, 2)))[0]          # excitation only in a 2-dim subspace
Zd = (R.normal(size=(T, 2)) @ basis.T)
A_disc = np.eye(dd) * 1.0; A_und = np.eye(dd) * 1.0
for z in Zd:
    A_disc = rho * A_disc + np.outer(z, z)                          # rho^t * lam*I + sum rho^(t-i) z z^T
    A_und = rho * A_und + (1 - rho) * np.eye(dd) + np.outer(z, z)   # lam*I + sum rho^(t-i) z z^T
Np = np.linalg.svd(np.eye(dd) - basis @ basis.T)[0][:, :dd - 2]       # unexcited directions
e_disc = np.linalg.eigvalsh(Np.T @ A_disc @ Np).max(); e_und = np.linalg.eigvalsh(Np.T @ A_und @ Np).min()
check("P5.6-windup", "discounted prior: curvature in unexcited directions = rho^T (-> 0, wind-up); undiscounted prior: stays lam",
      f"discounted={e_disc:.1e} (rho^T={rho**T:.1e}), undiscounted={e_und:.3f}", "discounted < 1e-10 (exact: rho^T; fp floor ~u*|A|), undiscounted ~ 1",
      e_disc < 1e-10 and abs(e_und - 1) < 1e-9)
finish()
