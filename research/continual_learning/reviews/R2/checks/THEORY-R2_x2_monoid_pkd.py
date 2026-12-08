"""THEORY-R2 check on X2 (PROPOSAL §0, Q1-Q3, §3 T1/T2, App. A.1-A.2).

 (a) "Additive and exact and bounded forces (by Pitman-Koopman-Darmois) a model log-linear in a fixed statistic"
     (§0, Q2).  X2 defines "additive" as a fold in ANY commutative monoid (App. A.1).  Counterexample in X2's own
     sense: i.i.d. Uniform(0, theta).  The state (n, max y) is a fold in the commutative monoid (N x R, (+, max)),
     bounded (2 numbers), order-invariant, mergeable, and the log-likelihood function
         L(theta) = -n log theta  if theta >= max y,  -inf otherwise
     is an exact function of it, yet the family is not an exponential family (its support depends on theta --
     exactly the PKD regularity condition that App. A.2(a) states and §0/Q2 drop).
 (b) Converse direction for conditional models: logistic regression IS log-linear in a fixed statistic
     (p(y|x) = exp(y theta.x - log(1 + e^{theta.x}))), and T = sum_i y_i x_i is the classical sufficient statistic
     for theta GIVEN the design; yet two datasets with identical (n, T) and different designs have different
     log-likelihood functions and different MLEs.  A continual learner needs the design-dependent log-partition
     sum, so "log-linear in a fixed statistic" does not give a bounded continual state for conditional models
     (consistent with FORGETTING_THEORY Prop 4.5 and X1 Thm 1; the transfer of PKD to conditional models that X2
     marks [HYP] is answered by X1 Thm 1: finite span of the per-sample loss).
 (c) T1 / Cor. A.1 "forgetting relative to joint training is identically 0 for any task order" applies to the
     commutative fast path only.  The latent-context fork layer (lace_fork.ForkLACE, mode 'fork') assigns blocks
     greedily (MAP under a CRP prior) and is order dependent: the same multiset of samples presented in two orders
     yields different numbers of contexts and different predictions.  X2's code is imported READ-ONLY.

Run (from the research root):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src taskset -c 51 \
     /workspace/venvs/clr/bin/python reviews/R2/checks/THEORY-R2_x2_monoid_pkd.py
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

OUT = os.path.splitext(os.path.abspath(__file__))[0]
res = {}

# ---------------------------------------------------------------- (a) max-monoid state, Uniform(0, theta)
rng = np.random.default_rng(0)
y = rng.uniform(0, 3.7, size=1000)


def fold(ys):
    return (len(ys), float(np.max(ys)))


def merge(s1, s2):
    return (s1[0] + s2[0], max(s1[1], s2[1]))


def loglik_from_state(s, th):
    return -s[0] * np.log(th) if th >= s[1] else -np.inf


def loglik_raw(ys, th):
    return float(np.sum(np.where(ys <= th, -np.log(th), -np.inf)))


perm = rng.permutation(len(y))
s_a = fold(y)
s_b = merge(fold(y[perm[:300]]), fold(y[perm[300:]]))         # sharded, reordered
ths = np.concatenate([np.linspace(0.5, 3.6, 20), np.linspace(s_a[1], 8, 20)])
def same(a, b):
    return (np.isinf(a) and np.isinf(b) and a == b) or (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= 1e-12 * abs(b))


mismatch = sum(not same(loglik_from_state(s_a, t), loglik_raw(y, t)) for t in ths)
max_rel = max(abs(loglik_from_state(s_a, t) - loglik_raw(y, t)) / abs(loglik_raw(y, t)) for t in ths if t >= s_a[1])
res["a_uniform_max_monoid"] = {
    "state": s_a, "state_after_shard_merge_and_permutation": s_b, "states_identical": s_a == s_b,
    "loglik_mismatches_over_40_thetas_(tol 1e-12 rel)": int(mismatch), "max_rel_diff_finite_part": float(max_rel),
    "MLE_from_state": s_a[1],
    "note": "bounded, exact, order-invariant, mergeable fold in (N x R, (+, max)); Uniform(0,theta) is not an "
            "exponential family (support depends on theta), so 'additive+exact+bounded => exponential family' "
            "needs PKD's parameter-independent-support and real-linear-additivity hypotheses",
}

# ---------------------------------------------------------------- (b) logistic: classical sufficient stat != continual state
r = np.random.default_rng(1)
n, d = 40, 2
X1 = r.normal(size=(n, d))
y1 = (r.uniform(size=n) < 0.5).astype(float)
T = X1.T @ y1                                   # sufficient statistic for theta given the design X1
# a second design X2 with the SAME n and the SAME T = sum y x, but different x's
X2 = r.normal(size=(n, d)) * 1.7
y2 = y1.copy()
pos = np.where(y2 == 1)[0]
X2[pos[0]] += T - X2.T @ y2                      # shift one positive example so that sum y x matches
assert np.allclose(X2.T @ y2, T)


def nll(theta, X, yv):
    z = X @ theta
    return float(np.sum(np.logaddexp(0, z) - yv * z))


th_grid = r.normal(size=(20, d))
diffs = [abs((nll(t, X1, y1) - nll(t, X2, y2)) - (nll(th_grid[0], X1, y1) - nll(th_grid[0], X2, y2)))
         for t in th_grid]
m1 = minimize(nll, np.zeros(d), args=(X1, y1), method="BFGS").x
m2 = minimize(nll, np.zeros(d), args=(X2, y2), method="BFGS").x
res["b_logistic_same_n_and_sum_yx"] = {
    "sum_yx_design1": T.tolist(), "sum_yx_design2": (X2.T @ y2).tolist(),
    "max_nonconstant_loss_difference": float(max(diffs)),
    "MLE_design1": m1.tolist(), "MLE_design2": m2.tolist(),
    "MLE_distance": float(np.linalg.norm(m1 - m2)),
    "note": "log-linear in a fixed statistic, classical sufficient statistic of fixed size given the design, yet the "
            "objective (hence any future joint re-optimisation) is not determined: no bounded continual state",
}

# ---------------------------------------------------------------- (c) ForkLACE order dependence (X2 code, read-only)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "proposals", "X2", "proto")))
try:
    from lace_fork import ForkLACE

    def make_stream(seed):
        g = np.random.default_rng(seed)
        XA = g.integers(0, 2, size=(100, 3)); YA = XA[:, :1].copy()                 # regime A: y = x0
        XB = g.integers(0, 2, size=(100, 3)); YB = 1 - XB[:, :1]                     # regime B: y = 1 - x0
        return np.concatenate([XA, XB]), np.concatenate([YA, YB])

    def run(X, Y):
        m = ForkLACE(card=[2, 2, 2], d_out=1, K=2, order=2, W=10, mode="fork")
        for x, yv in zip(X, Y):
            m.observe(x, yv)
        probe = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1], [1, 1, 1]])
        preds = np.stack([m.predict_proba(p)[0] for p in probe])
        return m.n_contexts()[0], [int(sum(c[:, 0].sum() for c in [cc])) for cc in m.ctx[0]], preds

    rows = []
    for seed in range(3):
        X, Y = make_stream(seed)
        n_blocked, _, p_blocked = run(X, Y)                       # regime A then regime B
        g = np.random.default_rng(100 + seed)
        pi = g.permutation(len(X))
        n_shuf, _, p_shuf = run(X[pi], Y[pi])                      # same multiset, random order
        rows.append({"seed": seed, "contexts_A_then_B": n_blocked, "contexts_shuffled": n_shuf,
                     "max_pred_diff_on_probes": float(np.abs(p_blocked - p_shuf).max())})
    res["c_forklace_order_dependence"] = {
        "rows": rows,
        "note": "same multiset of 200 samples; T1's permutation invariance holds for mode 'static' (pure addition), "
                "not for the fork layer, whose block-to-context assignment is a sequential greedy decision",
    }
except Exception as e:                                              # pragma: no cover
    res["c_forklace_order_dependence"] = {"error": repr(e)}

with open(OUT + ".json", "w") as f:
    json.dump(res, f, indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
