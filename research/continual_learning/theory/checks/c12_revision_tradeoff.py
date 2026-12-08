"""Checks for Thm 5.5 / 5.6 (preservation vs revision):
 (a) exponentially-weighted RLS == exact minimiser of sum rho^(t-i)(y_i - w.z_i)^2 + rho^t lam |w|^2;
 (b) local-level model w_t = w_{t-1} + eta (var q), y_t = w_t + eps (var r): EWMA estimator with factor
     rho has steady-state MSE(rho) = r(1-rho)/(1+rho) + q rho^2/(1-rho^2) (Monte Carlo);
 (c) q = 0 => MSE decreasing in rho (no forgetting optimal); q > 0 => interior optimum rho* < 1;
 (d) rho* == 1 - K_ss (steady-state Kalman gain) and MSE(rho*) == P_ss;
 (e) contradiction: for a repeated input with old target y0 and new y1, any prediction p has
     (p-y0)^2 + (p-y1)^2 >= (y1-y0)^2/2: zero forgetting of the old prediction costs (y1-y0)^2 on the new."""
import numpy as np
from scipy.optimize import minimize_scalar
from common import check, info, finish, rng

R = rng(12)
# (a)
d, T, rho, lam = 5, 300, 0.97, 0.5
Z = R.normal(size=(T, d)); y = Z @ R.normal(size=d) + 0.1 * R.normal(size=T)
P = np.eye(d) / lam; w = np.zeros(d)
for z, yy in zip(Z, y):
    Pz = P @ z; g = Pz / (rho + z @ Pz)
    w = w + g * (yy - z @ w); P = (P - np.outer(g, Pz)) / rho
wts = rho ** (T - 1 - np.arange(T))
w_ex = np.linalg.solve(rho ** T * lam * np.eye(d) + (Z * wts[:, None]).T @ Z, (Z * wts[:, None]).T @ y)
check("T5.5a", "EW-RLS == argmin sum rho^(t-i) sq.err + rho^t lam |w|^2", float(np.abs(w - w_ex).max()), "< 1e-9",
      np.abs(w - w_ex).max() < 1e-9)


def mse_formula(rho, q, r):
    return r * (1 - rho) / (1 + rho) + q * rho ** 2 / (1 - rho ** 2)


def mse_mc(rho, q, r, T=200000):
    eta = np.sqrt(q) * R.normal(size=T); eps = np.sqrt(r) * R.normal(size=T)
    wt = np.cumsum(eta); yt = wt + eps
    est = np.empty(T); e = 0.0
    for t in range(T):
        e = rho * e + (1 - rho) * yt[t]; est[t] = e
    burn = int(20 / (1 - rho)) + 100
    return np.mean((est[burn:] - wt[burn:]) ** 2)


ok = True
for (q, r, rh) in [(0.01, 1.0, 0.9), (0.01, 1.0, 0.7), (0.0, 1.0, 0.95), (0.1, 0.5, 0.5)]:
    a, b = mse_formula(rh, q, r), mse_mc(rh, q, r)
    ok &= abs(a - b) / a < 0.05
    info(f"q={q}, r={r}, rho={rh}: formula {a:.4f}, Monte Carlo {b:.4f}")
check("T5.6b", "EWMA steady-state MSE formula matches Monte Carlo", "see INFO", "rel diff < 5%", ok)

rhos = np.linspace(0.5, 0.999, 200)
m0 = mse_formula(rhos, 0.0, 1.0)
check("T5.6c0", "q=0 (stationary): MSE strictly decreasing in rho (optimal: no forgetting)", bool(np.all(np.diff(m0) < 0)),
      "True", bool(np.all(np.diff(m0) < 0)))
q, r = 0.01, 1.0
opt = minimize_scalar(lambda x: mse_formula(x, q, r), bounds=(0.0, 0.99999), method="bounded", options={"xatol": 1e-12})
Pm = 1.0
for _ in range(100000):                    # steady-state Kalman (local level)
    Pp = Pm + q; K = Pp / (Pp + r); Pm = (1 - K) * Pp
check("T5.6c", "q>0 (drifting truth): interior optimum rho* < 1", f"rho*={opt.x:.5f}", "< 1", opt.x < 1 - 1e-3)
check("T5.6d", "rho* == 1 - K_ss and MSE(rho*) == P_ss (EWMA = steady-state Kalman filter)",
      f"rho*={opt.x:.6f} vs 1-K={1-K:.6f}; MSE*={opt.fun:.6f} vs P_ss={Pm:.6f}", "< 1e-5",
      abs(opt.x - (1 - K)) < 1e-5 and abs(opt.fun - Pm) < 1e-5)
y0, y1 = 0.3, 1.7
ps = np.linspace(-2, 4, 100001); tot = (ps - y0) ** 2 + (ps - y1) ** 2
check("T5.5e", "contradiction: min_p (p-y0)^2+(p-y1)^2 == (y1-y0)^2/2, at the mean", f"{tot.min():.6f}",
      f"== {(y1-y0)**2/2:.6f}", abs(tot.min() - (y1 - y0) ** 2 / 2) < 1e-8)
finish()
