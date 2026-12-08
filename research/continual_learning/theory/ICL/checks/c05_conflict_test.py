"""C05 - Conflict detection when the shared-model assumption may fail (ICL_EXTENSIONS Q7, Q9).

Statistic Delta = RSS_pooled - RSS_old - RSS_new (nested linear models; known in econometrics as the Chow test,
derived independently in ICL_EXTENSIONS Thm Q7.1).
  (a) Delta computed from RLS sufficient statistics (A, b) only == Delta from raw data.
  (b) Pythagoras: Delta = ||X_o(w_pool - w_o)||^2 + ||X_n(w_pool - w_n)||^2  => accepting at threshold tau bounds the
      movement of the old task's fitted outputs by sqrt(tau) ("forgetting budget = test threshold").
  (c) Size: under H0, Delta/sigma^2 ~ chi2_q with q = dim(row(X_o) cap row(X_n)); empirical type-I error ~= alpha,
      including a rank-deficient partial-overlap case (q=2).
  (d) Power: empirical rejection rate vs the noncentral chi-square prediction.
  (e) Unknown sigma: F-test size.
"""
import sys
import numpy as np
from scipy import stats
from _common import report, summary

rng = np.random.default_rng(5)


def delta_raw(Xo, yo, Xn, yn):
    rss = lambda X, y: float(np.sum((X @ np.linalg.lstsq(X, y, rcond=None)[0] - y) ** 2))
    return rss(np.vstack([Xo, Xn]), np.concatenate([yo, yn])) - rss(Xo, yo) - rss(Xn, yn)


def delta_stats(Ao, bo, An, bn):
    pin = lambda A: np.linalg.pinv(A, rcond=1e-12, hermitian=True)
    return float(bo @ pin(Ao) @ bo + bn @ pin(An) @ bn - (bo + bn) @ pin(Ao + An) @ (bo + bn))


n, mo, mn, sigma, alpha = 8, 30, 20, 0.5, 0.05
Xo, Xn = rng.standard_normal((mo, n)), rng.standard_normal((mn, n))
ws = rng.standard_normal(n)
yo, yn = Xo @ ws + sigma * rng.standard_normal(mo), Xn @ ws + sigma * rng.standard_normal(mn)
d1, d2 = delta_raw(Xo, yo, Xn, yn), delta_stats(Xo.T @ Xo, Xo.T @ yo, Xn.T @ Xn, Xn.T @ yn)
report("C05a Delta from raw data vs from sufficient statistics (A,b) only", f"{d1:.6f} vs {d2:.6f}", "equal", abs(d1 - d2) < 1e-8 * (1 + abs(d1)))
wo, wn = np.linalg.lstsq(Xo, yo, rcond=None)[0], np.linalg.lstsq(Xn, yn, rcond=None)[0]
wp = np.linalg.lstsq(np.vstack([Xo, Xn]), np.concatenate([yo, yn]), rcond=None)[0]
pyth = np.sum((Xo @ (wp - wo)) ** 2) + np.sum((Xn @ (wp - wn)) ** 2)
report("C05b Pythagoras: Delta == ||X_o(w_p-w_o)||^2 + ||X_n(w_p-w_n)||^2", f"{d1:.6f} vs {pyth:.6f}", "equal", abs(d1 - pyth) < 1e-8 * (1 + d1))

# partial-overlap design: row spaces of dim 5 and 5 in R^8 sharing a 2-dim subspace -> q = 2
Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
Bo, Bn = Q[:, :5], Q[:, 3:8]
designs = {"full rank (q=8)": (lambda: rng.standard_normal((mo, n)), lambda: rng.standard_normal((mn, n)), 8),
           "partial overlap (q=2)": (lambda: rng.standard_normal((mo, 5)) @ Bo.T, lambda: rng.standard_normal((mn, 5)) @ Bn.T, 2)}
for name, (go, gn, q) in designs.items():
    Xo, Xn = go(), gn()
    rk = np.linalg.matrix_rank(Xo) + np.linalg.matrix_rank(Xn) - np.linalg.matrix_rank(np.vstack([Xo, Xn]))
    thr = sigma ** 2 * stats.chi2.ppf(1 - alpha, q)
    rej = 0
    trials = 4000
    for t in range(trials):
        ws = rng.standard_normal(n)
        yo, yn = Xo @ ws + sigma * rng.standard_normal(mo), Xn @ ws + sigma * rng.standard_normal(mn)
        rej += delta_stats(Xo.T @ Xo, Xo.T @ yo, Xn.T @ Xn, Xn.T @ yn) > thr
    se = np.sqrt(alpha * (1 - alpha) / trials)
    report(f"C05c H0 {name}: q from ranks = {rk}; empirical type-I error at alpha={alpha}", f"{rej / trials:.4f}", f"{alpha} +/- {3 * se:.4f}", rk == q and abs(rej / trials - alpha) < 3 * se)
    # power
    rows = []
    ok = True
    for mag in (0.1, 0.2, 0.4):
        dvec = (Bo[:, 3:5] if q == 2 else np.eye(n)[:, :2]) @ rng.standard_normal(2)
        dvec = mag * dvec / np.linalg.norm(dvec)
        lam = delta_stats(Xo.T @ Xo, Xo.T @ (Xo @ np.zeros(n)), Xn.T @ Xn, Xn.T @ (Xn @ dvec)) / sigma ** 2   # noise-free Delta / sigma^2
        pred = stats.ncx2.sf(thr / sigma ** 2, q, lam)
        rej = 0
        for t in range(1500):
            ws = rng.standard_normal(n)
            yo, yn = Xo @ ws + sigma * rng.standard_normal(mo), Xn @ (ws + dvec) + sigma * rng.standard_normal(mn)
            rej += delta_stats(Xo.T @ Xo, Xo.T @ yo, Xn.T @ Xn, Xn.T @ yn) > thr
        emp = rej / 1500
        ok &= abs(emp - pred) < 4 * np.sqrt(max(pred * (1 - pred), 1e-4) / 1500)
        rows.append(f"|d|={mag}: lambda={lam:.1f} pred={pred:.3f} emp={emp:.3f}")
    report(f"C05d power {name}", "; ".join(rows), "empirical == noncentral chi2 prediction", ok)

# (e) unknown sigma: F test
Xo, Xn = rng.standard_normal((mo, n)), rng.standard_normal((mn, n))
dof = mo + mn - 2 * n
thrF = stats.f.ppf(1 - alpha, n, dof)
rej = 0
for t in range(4000):
    ws = rng.standard_normal(n)
    yo, yn = Xo @ ws + sigma * rng.standard_normal(mo), Xn @ ws + sigma * rng.standard_normal(mn)
    rss_sep = sum(float(np.sum((X @ np.linalg.lstsq(X, y, rcond=None)[0] - y) ** 2)) for X, y in ((Xo, yo), (Xn, yn)))
    rej += (delta_raw(Xo, yo, Xn, yn) / n) / (rss_sep / dof) > thrF
se = np.sqrt(alpha * (1 - alpha) / 4000)
report("C05e unknown sigma, F(q, m_o+m_n-r_o-r_n) test: empirical type-I error", f"{rej / 4000:.4f}", f"{alpha} +/- {3 * se:.4f}", abs(rej / 4000 - alpha) < 3 * se)
sys.exit(summary("c05_conflict_test"))
