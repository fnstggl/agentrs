"""Checks for Prop 4.3 (Bayesian linear-Gaussian posterior mean == ridge; Kalman filter with F=I, Q=0 ==
RLS == joint ridge), Prop 4.5 (logistic loss: L(th) = sum log(2cosh(th.a/2)) - th.(sum a)/2, so the loss
function is determined by the unsigned multiset {+-a_i} and sum a_i: no fixed-size exact statistic) and
Cor 4.6 (equal first and second moments do NOT determine the logistic minimiser)."""
import numpy as np
from scipy.optimize import minimize
from common import check, info, finish, rng

R = rng(9)
# ---- Prop 4.3: Kalman filter (static state) == ridge
d, N, s2, tau2 = 6, 400, 0.3 ** 2, 2.0
Z = R.normal(size=(N, d)); w = R.normal(size=d); y = Z @ w + np.sqrt(s2) * R.normal(size=N)
m, Pk = np.zeros(d), tau2 * np.eye(d)
for z, yy in zip(Z, y):
    S = z @ Pk @ z + s2; K = Pk @ z / S
    m = m + K * (yy - z @ m); Pk = Pk - np.outer(K, z @ Pk)
lam = s2 / tau2
w_ridge = np.linalg.solve(lam * np.eye(d) + Z.T @ Z, Z.T @ y)
Sig_post = s2 * np.linalg.inv(lam * np.eye(d) + Z.T @ Z)
check("P4.3", "Kalman filter (F=I,Q=0,R=s2,P0=tau2 I) mean == ridge(lam=s2/tau2); cov == s2 A^-1",
      f"mean err={np.abs(m-w_ridge).max():.1e}, cov err={np.abs(Pk-Sig_post).max():.1e}", "< 1e-10",
      np.abs(m - w_ridge).max() < 1e-10 and np.abs(Pk - Sig_post).max() < 1e-10)

# ---- Prop 4.5 identity
def L(th, A):
    return np.logaddexp(0, -A @ th).sum()


def L_even_plus_linear(th, A):
    u = A @ th
    return (np.logaddexp(u / 2, -u / 2)).sum() - th @ A.sum(0) / 2   # log(2cosh(u/2)) = logaddexp(u/2,-u/2)


A = R.normal(size=(50, 3))
ths = R.normal(size=(200, 3)) * 3
err = max(abs(L(t, A) - L_even_plus_linear(t, A)) for t in ths)
check("P4.5a", "logistic identity sum softplus(-th.a) == sum log 2cosh(th.a/2) - th.sum(a)/2", float(err), "< 1e-10", err < 1e-10)
a, b = R.normal(size=3), R.normal(size=3)
D1 = np.array([a, b, -a - b]); D2 = -D1                              # different datasets, same unsigned multiset, same sum (0)
err = max(abs(L(t, D1) - L(t, D2)) for t in ths)
F = R.normal(size=(20, 3)) + 0.5                                       # arbitrary future data
reg = lambda t: 0.01 * t @ t
m1 = minimize(lambda t: L(t, np.vstack([D1, F])) + reg(t), np.zeros(3), method="BFGS", options={"gtol": 1e-12}).x
m2 = minimize(lambda t: L(t, np.vstack([D2, F])) + reg(t), np.zeros(3), method="BFGS", options={"gtol": 1e-12}).x
check("P4.5b", "sign-flipped datasets {a,b,-a-b} vs {-a,-b,a+b}: identical loss functions and identical minimisers with any future data",
      f"loss diff={err:.1e}, minimiser diff={np.abs(m1-m2).max():.1e}", "< 1e-8", err < 1e-8 and np.abs(m1 - m2).max() < 1e-6)

# ---- Cor 4.6: same (sum a, sum a a^T), different logistic minimisers
n = 30
A1 = R.normal(size=(n, 3)) + np.array([1.0, -0.5, 0.3])
one = np.ones(n) / np.sqrt(n)
Bq = np.linalg.qr(np.column_stack([one, R.normal(size=(n, n - 1))]))[0]   # first column = +-one
Bq[:, 0] = one
Qs = np.linalg.qr(R.normal(size=(n - 1, n - 1)))[0]
Q = Bq @ np.block([[np.ones((1, 1)), np.zeros((1, n - 1))], [np.zeros((n - 1, 1)), Qs]]) @ Bq.T   # orthogonal, Q 1 = 1
A2 = Q @ A1
mom = max(np.abs(A1.sum(0) - A2.sum(0)).max(), np.abs(A1.T @ A1 - A2.T @ A2).max())
w1 = minimize(lambda t: L(t, A1) + reg(t), np.zeros(3), method="BFGS", options={"gtol": 1e-12}).x
w2 = minimize(lambda t: L(t, A2) + reg(t), np.zeros(3), method="BFGS", options={"gtol": 1e-12}).x
check("C4.6", "datasets with identical first and second moments give different logistic minimisers",
      f"moment diff={mom:.1e}, minimiser diff={np.abs(w1-w2).max():.3f}", "moments < 1e-10, minimisers differ > 1e-2",
      mom < 1e-10 and np.abs(w1 - w2).max() > 1e-2)
# ...whereas for squared loss the same moments give the same ridge solution (sufficiency of (A,B))
Y1 = np.ones(n)
r1 = np.linalg.solve(np.eye(3) + A1.T @ A1, A1.T @ Y1); r2 = np.linalg.solve(np.eye(3) + A2.T @ A2, A2.T @ Y1)
check("T4.1c", "same moments -> identical ridge solutions (squared loss; targets y=1 so B = sum a)",
      float(np.abs(r1 - r2).max()), "< 1e-10", np.abs(r1 - r2).max() < 1e-10)
finish()
