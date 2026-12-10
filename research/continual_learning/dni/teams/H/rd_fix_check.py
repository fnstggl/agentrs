"""Numerical checks for the corrected RD-1 / RD-2 / RD-4 statements in PROPOSED_REGISTRY_EDITS.md.
Pure numpy, < 10 s.   taskset -c 49 /workspace/venvs/clr/bin/python dni/teams/H/rd_fix_check.py"""
import itertools
import json
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np  # noqa: E402

rng = np.random.default_rng(0)
out = {}

# ---- RD-1(a) scope: with REAL targets (unit weights, fixed inputs) the kernel argument applies on any support, also
#      M = {0, 1, sqrt2} where one-hot count histories are injective (K-T1): find Y, Y' with equal (S, B, n) and
#      different sum phi'(x) y for phi' = z^2.
M = np.array([0.0, 1.0, np.sqrt(2.0)])
Tau = np.c_[np.ones(3), M]                          # tau = (1, z) at the three support points (one input each)
d = np.linalg.svd(Tau.T)[2][-1]                     # delta in ker(Tau^T): sum_i tau_i delta_i = 0
out["RD1a_real_targets"] = {"delta": d.round(6).tolist(), "sum_tau_delta": float(np.abs(Tau.T @ d).max()),
                            "sum_phi_delta": float(M ** 2 @ d)}

# ---- RD-1(a') tau-collision: two inputs with the same tau and different phi' -> one-hot unit-weight histories clash
#      (the swap construction), on any support containing such a pair.
x1, x2 = (1.0, "a"), (1.0, "b")                    # same tau = (1, 1); phi'(a) = 0, phi'(b) = 1
hA = [(x1, 1), (x2, 0)]; hB = [(x1, 0), (x2, 1)]
st = lambda h: (sum(1 for _ in h), sum(y for _, y in h), sum(x[0] * y for x, y in h))
phi = {"a": 0.0, "b": 1.0}
out["RD1a_prime_collision"] = {"states_equal": st(hA) == st(hB),
                               "sum_phi_y_A": sum(phi[x[1]] * y for x, y in hA), "sum_phi_y_B": sum(phi[x[1]] * y for x, y in hB)}

# ---- RD-1.1 corrected: g o tau exactly transportable iff g = linear on tau(M). Binary z, g = z^3: T = id works.
z = rng.integers(0, 2, 200).astype(float)
out["RD1_1_binary_cube"] = {"g_equals_linear_on_support": bool(np.allclose(z ** 3, z))}

# ---- RD-2(b) corrected precision lam (M^T M)^+ ; RD-2(c) lambda / n condition
D, k, n, lam = 6, 3, 40, 2.0
Psi = rng.normal(size=(n, D)); Y = rng.normal(size=(n, 2)); Mm = rng.normal(size=(k, D))
Z = Psi @ Mm.T
w_true = Mm.T @ np.linalg.solve(Z.T @ Z + lam * np.eye(k), Z.T @ Y)
Q = np.linalg.qr(Mm.T)[0]
gen = lambda P: Q @ np.linalg.solve(Q.T @ Psi.T @ Psi @ Q + lam * P, Q.T @ Psi.T @ Y)
P_ok = Q.T @ np.linalg.pinv(Mm.T @ Mm) @ Q
P_alt = Q.T @ (Mm.T @ np.linalg.inv(Mm @ Mm.T) @ np.linalg.inv(Mm @ Mm.T) @ Mm) @ Q
out["RD2b"] = {"pinv_MtM_matches": bool(np.allclose(gen(P_ok), w_true)),
               "explicit_Mt_MMt^-2_M_matches": bool(np.allclose(gen(P_alt), w_true)),
               "literal_MMt^-1_matches": bool(np.allclose(gen(np.linalg.inv(Mm @ Mm.T)), w_true))}
D = 8
wstar = rng.normal(size=D)
Qa, Qb = np.linalg.qr(rng.normal(size=(D, D)))[0], np.linalg.qr(rng.normal(size=(D, D)))[0]
M1, M2 = np.eye(D), Qa @ np.diag(np.linspace(0.5, 2.0, D)) @ Qb          # well-conditioned (cond 4) invertible M
rows = []
for nn in (100, 1000, 10000, 100000):
    Ps = rng.normal(size=(nn, D)); yy = Ps @ wstar + rng.normal(size=nn)
    Xq = rng.normal(size=(2000, D))
    def pred(Mx, lamv):
        Zz = Ps @ Mx.T
        w = np.linalg.solve(Zz.T @ Zz + lamv * np.eye(D), Zz.T @ yy)
        return (Xq @ Mx.T) @ w
    rows.append({"n": nn, "fixed_lambda_10": float(np.abs(pred(M1, 10.0) - pred(M2, 10.0)).max()),
                 "lambda_n_over_1000": float(np.abs(pred(M1, nn / 1000) - pred(M2, nn / 1000)).max()),
                 "lambda_n_over_10": float(np.abs(pred(M1, nn / 10) - pred(M2, nn / 10)).max())})
out["RD2c_M_dependence_of_predictor"] = rows

# ---- RD-4 replacement for (c): the state bounds the unidentified backward-transfer evidence.
#      With T = least squares of g on tau over the OLD data (sum e tau^T = 0), for every old class c:
#      h_c^T E^{-1} h_c <= RSS_c,  h_c = sum_old e y_c,  E = sum_old e e^T,  RSS_c = n_c - b_c^T S^{-1} b_c (from state).
def bound_check(n_old=300, m=4, dg=3, C=5, seed=0, attain=False):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n_old, m - 1)); tau = np.c_[np.ones(n_old), X]
    y = r.integers(0, C, n_old); Yc = np.eye(C)[y]
    g = np.tanh(X @ r.normal(size=(m - 1, dg))) + 0.3 * r.normal(size=(n_old, dg)) + 0.5 * Yc[:, :dg]
    if attain:                                       # g's residual proportional to class-0 residual: equality case
        S = tau.T @ tau; beta = np.linalg.solve(S, tau.T @ Yc[:, 0]); g = (Yc[:, 0] - tau @ beta)[:, None]
    T = np.linalg.lstsq(tau, g, rcond=None)[0]; e = g - tau @ T
    S = tau.T @ tau; B = tau.T @ Yc
    E = e.T @ e
    res = []
    for c in range(C):
        h = e.T @ Yc[:, c]
        rss = Yc[:, c].sum() - B[:, c] @ np.linalg.solve(S, B[:, c])
        lhs = float(h @ np.linalg.solve(E, h)) if np.linalg.matrix_rank(E) == len(E) else float("nan")
        res.append((lhs, float(rss)))
    return res
chk = [bound_check(seed=s) for s in range(20)]
out["RD4_cs_bound"] = {"violations": int(sum(l > r_ + 1e-9 for rr in chk for l, r_ in rr)),
                       "n_checked": int(sum(len(rr) for rr in chk)),
                       "mean_ratio_lhs_over_rss": float(np.mean([l / r_ for rr in chk for l, r_ in rr])),
                       "attained_case": bound_check(attain=True)[0]}
# K-T4 toy: old z = {0,1,1,2}, g = z^2, class A = the two z=1 points: sum_A e = -1; bound sqrt(E * RSS_A)
zo = np.array([0., 1., 1., 2.]); X = np.c_[np.ones(4), zo]; e = zo ** 2 - X @ np.linalg.lstsq(X, zo ** 2, rcond=None)[0]
yA = np.array([0., 1., 1., 0.])
rssA = yA.sum() - (X.T @ yA) @ np.linalg.solve(X.T @ X, X.T @ yA)
out["RD4_KT4_toy"] = {"sum_A_e": float(e @ yA), "bound_sqrt_E_RSS": float(np.sqrt((e @ e) * rssA)),
                      "E": float(e @ e), "RSS_A": float(rssA)}
print(json.dumps(out, indent=1))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "rd_fix_check.json"), "w") as f:
    json.dump(out, f, indent=1)
