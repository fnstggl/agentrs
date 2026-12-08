"""Check for Prop 4.8 (removing data from analytic statistics, 'unlearning'): subtracting rank-one terms
(from A or by hyperbolic Cholesky downdating of the factor) has forward error amplified by
kappa(A_after) * ||A_before|| / ||A_after||, whereas refactoring from the retained data only pays kappa(A_after).
Reference: exact (256-bit) ridge on the retained data."""
import numpy as np
import mpmath as mp
from scipy.linalg import cholesky, solve_triangular
from common import check, info, finish, rng

mp.mp.prec = 256
R = rng(16)


def exact_ridge(Z, Y, lam):
    d = Z.shape[1]
    A = mp.matrix(d, d); b = mp.matrix(d, 1)
    for i in range(d):
        for j in range(i, d):
            A[i, j] = mp.fsum(mp.mpf(float(Z[n, i])) * mp.mpf(float(Z[n, j])) for n in range(len(Z))) + (mp.mpf(lam) if i == j else 0)
            A[j, i] = A[i, j]
        b[i] = mp.fsum(mp.mpf(float(Z[n, i])) * mp.mpf(float(Y[n])) for n in range(len(Z)))
    w = mp.lu_solve(A, b)
    return np.array([float(w[i]) for i in range(d)])


def chol_downdate(L, x):
    L = L.copy(); x = x.copy(); n = len(x)
    for k in range(n):
        r2 = L[k, k] ** 2 - x[k] ** 2
        if r2 <= 0:
            raise FloatingPointError("downdate lost positive definiteness")
        r = np.sqrt(r2); c = r / L[k, k]; s = x[k] / L[k, k]; L[k, k] = r
        if k + 1 < n:
            L[k + 1:, k] = (L[k + 1:, k] - s * x[k + 1:]) / c
            x[k + 1:] = c * x[k + 1:] - s * L[k + 1:, k]
    return L


d, n_keep, n_rm, lam = 8, 300, 30, 1e-8
rows = []
for scale in [1e0, 1e-2, 1e-4, 1e-6]:
    Zk = R.normal(size=(n_keep, d)); Zk[:, 0] *= scale           # retained data: weak in direction e1
    Zr = R.normal(size=(n_rm, d)); Zr[:, 0] *= 10.0              # removed data: strong in e1
    wt = R.normal(size=d)
    yk = Zk @ wt + 0.01 * R.normal(size=n_keep); yr = Zr @ wt + 0.01 * R.normal(size=n_rm)
    w_ex = exact_ridge(Zk, yk, lam)
    A_b = lam * np.eye(d) + Zk.T @ Zk + Zr.T @ Zr; B_b = Zk.T @ yk + Zr.T @ yr
    A_a = A_b - Zr.T @ Zr; B_a = B_b - Zr.T @ yr                     # subtraction of statistics
    w_sub = np.linalg.solve(A_a, B_a)
    try:
        L = cholesky(A_b, lower=True)
        for z in Zr:
            L = chol_downdate(L, z)
        w_hyp = solve_triangular(L.T, solve_triangular(L, B_a, lower=True), lower=False)
        e_hyp = np.linalg.norm(w_hyp - w_ex) / np.linalg.norm(w_ex)
    except FloatingPointError:
        e_hyp = np.inf
    w_ref = np.linalg.solve(lam * np.eye(d) + Zk.T @ Zk, Zk.T @ yk)  # refactor from retained data
    A_true = lam * np.eye(d) + Zk.T @ Zk
    kap = np.linalg.cond(A_true); ratio = np.linalg.norm(A_b, 2) / np.linalg.norm(A_true, 2)
    e_sub = np.linalg.norm(w_sub - w_ex) / np.linalg.norm(w_ex); e_ref = np.linalg.norm(w_ref - w_ex) / np.linalg.norm(w_ex)
    rows.append((kap, ratio, e_sub, e_hyp, e_ref))
    info(f"kappa_after={kap:.1e}, |A_before|/|A_after|={ratio:.1e}: rel err subtract={e_sub:.1e}, hyperbolic downdate={e_hyp:.1e}, refactor={e_ref:.1e}")
u = 2.0 ** -53
ok_bound = all(r[2] <= 100 * d * r[0] * r[1] * u for r in rows)
check("P4.8a", "subtraction-based unlearning: err <= c*d*kappa_after*(|A_before|/|A_after|)*u (c=100)", "see INFO", "all rows", ok_bound)
ok_ref = all(r[4] <= 100 * d * r[0] * u for r in rows)
check("P4.8b", "refactor from retained data: err <= c*d*kappa_after*u", "see INFO", "all rows", ok_ref)
worst = max(r[2] / max(r[4], 1e-300) for r in rows)
check("P4.8c", "worst-case accuracy loss of subtraction vs refactor", float(worst), "> 10 (amplification is real)", worst > 10)
finish()
