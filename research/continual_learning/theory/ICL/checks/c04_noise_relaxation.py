"""C04 - Noise: exact solution sets vs epsilon-optimal relaxations (ICL_EXTENSIONS Q2, Q9).

  (a) [THM-ours Q2.1] With noise having a density, cap_t G_t != empty a.s. iff rank([X_1;..;X_T]) = sum_t rank(X_t).
  (b) [THM-ours Q2.2] ICL-dagger is statistically inconsistent under task recurrence: error does not decrease with
      repetitions, pooled least squares (= RLS = ICL's noise-aware relaxation) decreases as 1/T.
  (c) [THM-ours Q2.3] Per-task chi-square slab relaxation: w* lies in every slab w.p. >= 1-delta; any point in the
      slabs has in-sample per-task error ||X_i(w-w*)|| <= 2 sqrt(s_i).
  (d) [THM-ours Q2.4] Aggregate O(n^2)-storage confidence ellipsoid: coverage >= 1-delta and per-task bound
      ||X_i(w-w*)||^2 <= 4 beta for every w in the ellipsoid.
  (e) [THM-ours Q2.5] Rank truncation at tau: ||X_i(w_T - w_i)|| <= tau ||w_T - w_i|| for every old task i.
"""
import sys
import numpy as np
from scipy import stats
from _common import report, summary, null_basis, pinv_abs

rng = np.random.default_rng(11)


def icl_step(w, K, X, y, abs_tol):
    if K.shape[1] == 0:
        return w, K
    Xb = X @ K
    return w + K @ (pinv_abs(Xb, abs_tol) @ (y - X @ w)), K @ null_basis(Xb, abs_tol=abs_tol)


def intersection_nonempty(Xs, ys, tol=1e-8):
    """cap_t {w: X_t^T X_t w = X_t^T y_t} != empty  <=>  the stacked system X_t w = P_{X_t} y_t is consistent."""
    rhs = [X @ np.linalg.pinv(X) @ y for X, y in zip(Xs, ys)]
    S, r = np.vstack(Xs), np.concatenate(rhs)
    w = np.linalg.lstsq(S, r, rcond=None)[0]
    return np.linalg.norm(S @ w - r) <= tol * (1 + np.linalg.norm(r))


n = 10
cases = {"ranks 3+4 (direct sum)": [(3, n), (4, n)], "ranks 6+6 > n": [(6, n), (6, n)], "recurrence X2 = X1": None}
for name, shapes in cases.items():
    cnt = 0
    for trial in range(200):
        if shapes is None:
            X1 = rng.standard_normal((3, n)); Xs = [X1, X1.copy()]
        else:
            Xs = [rng.standard_normal(s) for s in shapes]
        ws = rng.standard_normal(n)
        ys = [X @ ws + 0.1 * rng.standard_normal(X.shape[0]) for X in Xs]
        cnt += intersection_nonempty(Xs, ys)
    rk = np.linalg.matrix_rank(np.vstack(Xs)); sr = sum(np.linalg.matrix_rank(X) for X in Xs)
    expect = rk == sr
    report(f"C04a noisy tasks, {name}: rank(stack)={rk}, sum ranks={sr}; fraction of 200 trials with non-empty intersection",
           f"{cnt / 200:.2f}", "1.00" if expect else "0.00", (cnt == 200) if expect else (cnt == 0))

# (b) recurrence
sigma, m = 1.0, 40
X = rng.standard_normal((m, n))
base = sigma ** 2 * np.trace(np.linalg.inv(X.T @ X))
res = {}
for T in (1, 4, 16, 64):
    e_icl, e_rls = [], []
    for trial in range(200):
        ws = rng.standard_normal(n)
        ys = [X @ ws + sigma * rng.standard_normal(m) for _ in range(T)]
        w, K = np.zeros(n), np.eye(n)
        for y in ys:
            w, K = icl_step(w, K, X, y, 1e-10 * np.linalg.norm(X, 2))
        e_icl.append(np.sum((w - ws) ** 2))
        e_rls.append(np.sum((np.linalg.lstsq(np.vstack([X] * T), np.concatenate(ys), rcond=None)[0] - ws) ** 2))
    res[T] = (np.mean(e_icl), np.mean(e_rls))
report("C04b same full-rank task repeated T=1/4/16/64 times (sigma=1): ICL-dagger mean ||w-w*||^2",
       " / ".join(f"{res[T][0]:.3f}" for T in res), f"constant = sigma^2 tr((X^TX)^-1) = {base:.3f} (inconsistent)", abs(res[64][0] / base - 1) < 0.25)
report("C04b ... pooled least squares (RLS)", " / ".join(f"{res[T][1]:.4f}" for T in res), f"{base:.3f}/T", abs(res[64][1] * 64 / base - 1) < 0.25)

# (c) slabs, (d) ellipsoid
T, mt, delta = 20, 8, 0.1
cover_slab, cover_ell, bound_ok, ell_bound_ok, pool_in_slabs = 0, 0, True, True, 0
trials = 1000
for trial in range(trials):
    ws = rng.standard_normal(n)
    Xs = [rng.standard_normal((mt, n)) for _ in range(T)]
    ys = [Xt @ ws + sigma * rng.standard_normal(mt) for Xt in Xs]
    s = [sigma ** 2 * stats.chi2.ppf(1 - delta / T, np.linalg.matrix_rank(Xt)) for Xt in Xs]
    wls = [np.linalg.lstsq(Xt, yt, rcond=None)[0] for Xt, yt in zip(Xs, ys)]

    def in_slabs(w):
        return all(np.sum((Xt @ (w - wl)) ** 2) <= si for Xt, wl, si in zip(Xs, wls, s))   # L_i(w) - c_i <= s_i
    cover_slab += in_slabs(ws)
    A = sum(Xt.T @ Xt for Xt in Xs); b = sum(Xt.T @ yt for Xt, yt in zip(Xs, ys))
    wp = np.linalg.solve(A, b)
    beta = sigma ** 2 * stats.chi2.ppf(1 - delta, n)
    ins = (wp - ws) @ A @ (wp - ws) <= beta
    cover_ell += ins
    if in_slabs(wp):
        pool_in_slabs += 1
        bound_ok &= all(np.linalg.norm(Xt @ (wp - ws)) <= 2 * np.sqrt(si) + 1e-9 for Xt, si in zip(Xs, s))
    if ins:
        L = np.linalg.cholesky(A)
        for k in range(20):                                   # random boundary points of the ellipsoid
            u = rng.standard_normal(n); u /= np.linalg.norm(u)
            wb = wp + np.sqrt(beta) * np.linalg.solve(L.T, u)
            ell_bound_ok &= all(np.sum((Xt @ (wb - ws)) ** 2) <= 4 * beta + 1e-9 for Xt in Xs)
report(f"C04c per-task chi2 slabs (T={T}, delta={delta}): coverage of w* over {trials} trials", f"{cover_slab / trials:.3f}", f">= {1 - delta}", cover_slab / trials >= 1 - delta - 0.02)
report("C04c bound ||X_i(w-w*)|| <= 2 sqrt(s_i) for feasible points (tested on the pooled LS estimate when feasible)",
       f"held in all {pool_in_slabs} feasible cases", "always", bound_ok)
report("C04d aggregate ellipsoid (storage n^2): coverage", f"{cover_ell / trials:.3f}", f">= {1 - delta}", cover_ell / trials >= 1 - delta - 0.02)
report("C04d per-task bound ||X_i(w-w*)||^2 <= 4 beta on ellipsoid boundary points (when covered)", ell_bound_ok, "True", ell_bound_ok)

# (e) truncation bound
n5, T5 = 40, 12
V = np.linalg.qr(rng.standard_normal((n5, n5)))[0]
spec = np.logspace(0, -8, n5)                       # approximately low-rank inputs
Xs = [rng.standard_normal((6, n5)) @ np.diag(spec) @ V.T for _ in range(T5)]
ys = [Xt @ np.ones(n5) for Xt in Xs]
worst = 0.0
for tau in (1e-2, 1e-4, 1e-6):
    w, K = np.zeros(n5), np.eye(n5)
    snaps = []
    for Xt, yt in zip(Xs, ys):
        w, K = icl_step(w, K, Xt, yt + 1e-3 * rng.standard_normal(6), tau)
        snaps.append(w.copy())
    ratio = max(np.linalg.norm(Xs[i] @ (w - snaps[i])) / (tau * max(np.linalg.norm(w - snaps[i]), 1e-300)) for i in range(T5 - 1))
    worst = max(worst, ratio)
report("C04e truncated ICL (tau=1e-2,1e-4,1e-6): max_i ||X_i(w_T-w_i)|| / (tau ||w_T-w_i||)", f"{worst:.3f}", "<= 1", worst <= 1 + 1e-6)
sys.exit(summary("c04_noise_relaxation"))
