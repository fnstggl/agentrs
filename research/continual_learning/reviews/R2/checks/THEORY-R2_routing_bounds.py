"""THEORY-R2 numerical companion of theory/ROUTING_IMPOSSIBILITY.md.

 (a) Theorem R1 as a NEGATIVE CONTROL.  Two regimes with identical laws of the observable history (the agent only
     visits x <= 0, where f_0 = f_1 = x^2), different targets on the query region x > 0 (f_1 = -x^2 there).
     Any learner has P_0(misroute) + P_1(misroute) >= 1.  We run honest routers (Bayes likelihood ratio on the
     window, residual-based module selection, a history-feature classifier trained on labelled episodes) and two
     leaky ones (oracle task id; boundary signal + fixed alternating schedule).  The sum of the two error rates with
     a 95% Wilson interval is the leak detector: an interval entirely below 1 proves privileged information.
 (b) Two-point bounds vs exact Bayes risk for Gaussian regimes N(+mu,1) / N(-mu,1) with a window of W i.i.d.
     observations: exact Bayes error Phi(-mu sqrt W) between the lower bounds 1/4 exp(-KL) (Bretagnolle-Huber) and
     1/4 BC^(2W) (Bhattacharyya), and the upper bound 1/2 BC^W (X3 T3 / Chernoff at s = 1/2).
 (c) Fano for M regimes (means k*delta, k = 0..M-1): exact nearest-mean Bayes error vs the Fano lower bound.
 (d) Change detection: any detector with false-alarm prob alpha (no change in s+d steps) and miss prob beta
     (change at s, not detected by s+d) has alpha + beta >= 1/2 exp(-d KL(p1||p0)); CUSUM operating points.

Run (from the research root):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src taskset -c 51 \
     /workspace/venvs/clr/bin/python reviews/R2/checks/THEORY-R2_routing_bounds.py
"""
import json
import os

import numpy as np
from scipy.stats import norm

OUT = os.path.splitext(os.path.abspath(__file__))[0]
res = {}


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# ---------------------------------------------------------------- (a) negative control
f = [lambda x: x ** 2, lambda x: np.where(x <= 0, x ** 2, -x ** 2)]
sig, Wn, E = 0.1, 20, 4000
rng = np.random.default_rng(0)


def episode(k, r):
    xs = r.uniform(-1, 0, Wn)                         # visited region: regimes agree here
    ys = f[k](xs) + sig * r.normal(size=Wn)
    xq = r.uniform(0.2, 1.0)                          # query region: regimes disagree
    return xs, ys, xq


def router_bayes(xs, ys, r):
    ll = [-np.sum((ys - f[k](xs)) ** 2) / (2 * sig ** 2) for k in (0, 1)]
    if abs(ll[0] - ll[1]) < 1e-12:
        return int(r.integers(2))                     # exact tie: randomise
    return int(np.argmax(ll))


def router_residual(xs, ys, r):
    res_k = [np.mean(np.abs(ys - f[k](xs))) for k in (0, 1)]
    return int(r.integers(2)) if res_k[0] == res_k[1] else int(np.argmin(res_k))


# history-feature classifier: logistic regression on window summary features, trained on labelled episodes
def feats(xs, ys):
    return np.array([1.0, ys.mean(), ys.std(), xs.mean(), np.mean(ys - xs ** 2), np.max(ys)])


tr = np.random.default_rng(1)
Xtr, ytr = [], []
for e in range(4000):
    k = int(tr.integers(2)); xs, ys, _ = episode(k, tr)
    Xtr.append(feats(xs, ys)); ytr.append(k)
Xtr, ytr = np.array(Xtr), np.array(ytr)
wlr = np.zeros(Xtr.shape[1])
for it in range(3000):                                # plain gradient descent on the logistic loss
    p = 1 / (1 + np.exp(-Xtr @ wlr))
    wlr -= 0.5 * Xtr.T @ (p - ytr) / len(ytr)


def router_learned(xs, ys, r):
    return int(feats(xs, ys) @ wlr > 0)


rows = []
for name, kind in (("bayes_LR_on_window", "honest"), ("residual_selection", "honest"),
                   ("learned_history_classifier", "honest"), ("oracle_task_id", "leak"),
                   ("boundary_count_with_alternating_schedule", "leak")):
    r = np.random.default_rng(2)
    err = {0: 0, 1: 0}; cnt = {0: 0, 1: 0}
    boundaries = 0
    for e in range(E):
        k = e % 2                                     # alternating schedule, boundary between episodes
        xs, ys, xq = episode(k, r)
        if name == "bayes_LR_on_window":
            kh = router_bayes(xs, ys, r)
        elif name == "residual_selection":
            kh = router_residual(xs, ys, r)
        elif name == "learned_history_classifier":
            kh = router_learned(xs, ys, r)
        elif name == "oracle_task_id":
            kh = k
        else:
            kh = boundaries % 2                       # uses only the count of end_task() signals
        boundaries += 1
        err[k] += int(kh != k); cnt[k] += 1
    e0, e1 = err[0] / cnt[0], err[1] / cnt[1]
    lo0, hi0 = wilson(err[0], cnt[0]); lo1, hi1 = wilson(err[1], cnt[1])
    rows.append({"router": name, "kind": kind, "P0(err)": e0, "P1(err)": e1, "sum": e0 + e1,
                 "sum_95%_interval": [lo0 + lo1, hi0 + hi1],
                 "flag_leak (interval entirely below 1)": bool(hi0 + hi1 < 1.0)})
res["a_negative_control_TV0"] = rows

# ---------------------------------------------------------------- (b) two-point bounds vs exact
tab = []
for mu in (0.1, 0.3):
    BC = np.exp(-mu ** 2 / 2)                          # Bhattacharyya coefficient of N(mu,1), N(-mu,1)
    for W in (1, 4, 16, 64, 256):
        exact = norm.cdf(-mu * np.sqrt(W))             # Bayes error, equal priors
        KL = 2 * W * mu ** 2
        lb_kl = 0.25 * np.exp(-KL)
        lb_bc = 0.25 * BC ** (2 * W)
        ub = 0.5 * BC ** W
        r = np.random.default_rng(3)
        o = mu + r.normal(size=(20000, W))             # regime +mu, LR test decides sign of the mean
        mc = float(np.mean(o.mean(1) < 0))
        tab.append({"mu": mu, "W": W, "lower_BH_KL": lb_kl, "lower_bhattacharyya": lb_bc, "exact_bayes": exact,
                    "monte_carlo": mc, "upper_X3T3_chernoff": ub,
                    "ordered": bool(lb_kl <= exact + 1e-12 and lb_bc <= exact + 1e-12 and exact <= ub + 1e-12)})
res["b_two_point_bounds"] = tab

# ---------------------------------------------------------------- (c) Fano, M regimes
fano = []
for M, delta, W in ((8, 0.5, 1), (8, 0.5, 4), (32, 0.25, 4), (32, 0.25, 16)):
    mus = delta * np.arange(M)
    # mutual information I(K; mean of window) <= W * max pairwise KL / ... use the bound I <= max_k KL(P_k || P_bar),
    # computed by Monte Carlo of the mixture; and the cruder I <= W*(max diff)^2/2
    r = np.random.default_rng(4)
    K = r.integers(M, size=50000)
    xbar = mus[K] + r.normal(size=50000) / np.sqrt(W)
    khat = np.clip(np.rint(xbar / delta), 0, M - 1).astype(int)
    err = float(np.mean(khat != K))
    # exact mutual information by Monte Carlo of log p(xbar|k) - log mixture
    lp = norm.logpdf(xbar[:, None], loc=mus[None, :], scale=1 / np.sqrt(W))
    I = float(np.mean(lp[np.arange(50000), K] - (np.logaddexp.reduce(lp, axis=1) - np.log(M))))
    fano_lb = max(0.0, 1 - (I + np.log(2)) / np.log(M))
    fano.append({"M": M, "delta": delta, "W": W, "I(K;H) nats": I, "fano_lower": fano_lb, "bayes_error_MC": err,
                 "ordered": bool(fano_lb <= err + 0.01)})
res["c_fano"] = fano

# ---------------------------------------------------------------- (d) change detection lower bound vs CUSUM
mu = 0.5; KL = mu ** 2 / 2
cus = []
r = np.random.default_rng(5)
s0, R = 200, 20000
for h in (2.0, 4.0, 6.0):
    for d in (10, 30, 60):
        # H0: no change in s0 + d steps; H1: change at s0
        x0 = r.normal(size=(R, s0 + d))
        x1 = x0.copy(); x1[:, s0:] += mu
        def alarm(x):
            llr = mu * x - mu ** 2 / 2
            S = np.zeros(len(x)); fired = np.zeros(len(x), bool); fired_pre = np.zeros(len(x), bool)
            for t in range(x.shape[1]):
                S = np.maximum(0, S + llr[:, t]); fired |= S > h
                if t == s0 - 1:
                    fired_pre = fired.copy()
            return fired, fired_pre
        f0, _ = alarm(x0)
        f1, f1pre = alarm(x1)
        alpha = float(np.mean(f0)); beta = float(np.mean(~f1))
        cus.append({"h": h, "d": d, "alpha (false alarm by s+d)": alpha, "beta (no alarm by s+d after change at s)": beta,
                    "alpha+beta": alpha + beta, "lower_bound 1/2 exp(-d KL)": 0.5 * np.exp(-d * KL),
                    "respects_bound": bool(alpha + beta >= 0.5 * np.exp(-d * KL) - 1e-3)})
res["d_change_detection"] = cus

with open(OUT + ".json", "w") as fobj:
    json.dump(res, fobj, indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
