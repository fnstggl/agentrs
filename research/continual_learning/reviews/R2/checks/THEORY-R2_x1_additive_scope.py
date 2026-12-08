"""THEORY-R2 check on X1 (APPENDIX_PROOFS Thm 1, Cor 1, Cor 2; PROPOSAL F7).

X1 Theorem 1 (finite-dimensional loss span <=> finite objective-exact additive state) is correct as stated.
This script tests the *corollaries and glosses* drawn from it:

 (a) Cor 2 title "networks with trainable hidden units admit no finite exact additive state" and summary
     "cause 3 (trainable hidden units) cannot be removed with any bounded additive state".
     Counterexample: a one-hidden-layer network with QUADRATIC activation and trainable hidden weights AND biases,
     h(x) = sum_j a_j (w_j.x + c_j)^2, has finite separation rank (monomials of degree <= 2), so the joint
     squared-loss objective of ALL its parameters is an exact function of additive statistics of
     phi(x) = [monomials of degree <= 2].  We verify: loss-from-statistics == loss-from-raw-data, and a continual
     learner that keeps only the statistics follows exactly the same gradient-descent trajectory as joint training
     on the raw data while its hidden layer (the representation) changes.
     Contrast: numerical rank of the loss-evaluation matrix L[i, j] = loss(theta_j; d_i) (centred, mod constants)
     saturates for quadratic activations and for bias-free 1-D ReLU (separation rank 2), and keeps growing with the
     number of data points for tanh and for ReLU with bias (infinite span), as Thm 1 predicts.
 (b) F7 "Non-quadratic losses have no finite additive statistic (Theorem 1)" -- counterexamples: Gaussian
     regression with UNKNOWN noise variance (NLL non-quadratic in (w, log sigma)), Poisson rate NLL, quartic loss
     (y - w.x)^4: loss span finite, objective exact from additive statistics.
 (c) Role of the hypotheses "real non-negative weights" and "dimension independent of N": with integer
     multiplicities and datasets of size <= N, the N power sums per class (dimension N, continuous, additive)
     determine the multiset, hence ANY loss (here logistic) exactly.  Theorem 1 therefore separates "bounded
     independently of N" from "growing with N", not "finite" from "infinite".

Run (from the research root):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src taskset -c 51 \
     /workspace/venvs/clr/bin/python reviews/R2/checks/THEORY-R2_x1_additive_scope.py
"""
import json
import os
import sys

import numpy as np
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
OUT = os.path.splitext(os.path.abspath(__file__))[0]
res = {}


def monomials2(X):
    """[1, x_k, x_k x_l (k<=l)] for X (n, d)."""
    n, d = X.shape
    cols = [np.ones(n)] + [X[:, k] for k in range(d)]
    for k in range(d):
        for l in range(k, d):
            cols.append(X[:, k] * X[:, l])
    return np.stack(cols, 1)


def quad_net_coeffs(W, c, a, d):
    """coefficients g(theta) of h(x) = sum_j a_j (w_j.x + c_j)^2 in the monomial basis of monomials2."""
    # (w.x + c)^2 = c^2 + 2 c w.x + sum_k w_k^2 x_k^2 + 2 sum_{k<l} w_k w_l x_k x_l
    g = [torch.sum(a * c ** 2)]
    for k in range(d):
        g.append(torch.sum(a * 2 * c * W[:, k]))
    for k in range(d):
        for l in range(k, d):
            mult = 1.0 if k == l else 2.0
            g.append(torch.sum(a * mult * W[:, k] * W[:, l]))
    return torch.stack(g)


def quad_net_raw(W, c, a, X):
    return ((X @ W.T + c) ** 2) @ a


# ---------------------------------------------------------------- (a) quadratic-activation network, exact state
rng = np.random.default_rng(0)
d, H = 4, 6
Wt, ct, at = rng.normal(size=(H, d)), rng.normal(size=H), rng.normal(size=H)
tasks = []
for t in range(5):                       # 5 tasks on shifted input regions, targets from a hidden "teacher"
    X = rng.normal(loc=rng.normal(scale=2.0, size=d), size=(200, d))
    y = ((X @ Wt.T + ct) ** 2) @ at * 0.1 + np.sin(X[:, 0]) + 0.1 * rng.normal(size=200)
    tasks.append((X, y))

# statistics learner: A, b, yy accumulated additively, task by task (order-invariant sums)
p = monomials2(tasks[0][0]).shape[1]
A, b, yy, n = np.zeros((p, p)), np.zeros(p), 0.0, 0
for X, y in tasks:
    Phi = monomials2(X)
    A += Phi.T @ Phi
    b += Phi.T @ y
    yy += y @ y
    n += len(y)
At, bt = torch.tensor(A), torch.tensor(b)
Xall = torch.tensor(np.concatenate([X for X, _ in tasks]))
yall = torch.tensor(np.concatenate([y for _, y in tasks]))

# loss equality at random parameters
errs = []
for s in range(20):
    g0 = torch.Generator().manual_seed(100 + s)
    W = torch.randn(H, d, generator=g0); c = torch.randn(H, generator=g0); a = torch.randn(H, generator=g0)
    L_raw = torch.sum((yall - quad_net_raw(W, c, a, Xall)) ** 2)
    gq = quad_net_coeffs(W, c, a, d)
    L_st = yy - 2 * bt @ gq + gq @ At @ gq
    errs.append(abs(float(L_raw - L_st)) / float(L_raw))
res["a_quadnet_loss_rel_err_max"] = max(errs)


def gd(loss_fn, steps=300, lr=None):
    g0 = torch.Generator().manual_seed(7)
    W = (0.3 * torch.randn(H, d, generator=g0)).requires_grad_()
    c = (0.3 * torch.randn(H, generator=g0)).requires_grad_()
    a = (0.3 * torch.randn(H, generator=g0)).requires_grad_()
    opt = torch.optim.Adam([W, c, a], lr=1e-2)
    W0 = W.detach().clone()
    traj = []
    for k in range(steps):
        opt.zero_grad()
        L = loss_fn(W, c, a) / n
        L.backward()
        opt.step()
        traj.append(float(L.detach()))
    return W.detach(), c.detach(), a.detach(), traj, float(torch.norm(W.detach() - W0))


Wr, cr, ar, tr_raw, mov = gd(lambda W, c, a: torch.sum((yall - quad_net_raw(W, c, a, Xall)) ** 2))
Ws, cs, as_, tr_st, _ = gd(lambda W, c, a: yy - 2 * bt @ quad_net_coeffs(W, c, a, d)
                           + quad_net_coeffs(W, c, a, d) @ At @ quad_net_coeffs(W, c, a, d))
res["a_quadnet_GD_from_stats_vs_raw"] = {
    "max_abs_param_diff_after_300_Adam_steps": float(max((Wr - Ws).abs().max(), (cr - cs).abs().max(),
                                                         (ar - as_).abs().max())),
    "hidden_layer_moved_norm": mov,
    "final_loss_raw": tr_raw[-1], "final_loss_stats": tr_st[-1],
    "state_floats": int(p * (p + 1) // 2 + p + 2), "raw_floats": int(n * (d + 1)),
}


# ---------------------------------------------------------------- (a') loss-span rank: finite vs infinite
def centred_rank(Lmat, tol=1e-9):
    Lc = Lmat - Lmat.mean(axis=1, keepdims=True)        # remove additive constants in theta
    s = np.linalg.svd(Lc, compute_uv=False)
    return int((s > tol * s[0]).sum())


def loss_matrix(model, n_pts, n_theta=400, seed=0, dx=1):
    r = np.random.default_rng(seed)
    X = r.uniform(-2, 2, size=(n_pts, dx))
    Y = r.normal(size=n_pts)
    TH = r.normal(size=(n_theta, 6))
    L = np.zeros((n_pts, n_theta))
    for j, th in enumerate(TH):
        L[:, j] = (Y - model(X, th)) ** 2
    return L


models = {
    "quadratic_act_with_bias (finite)": lambda X, th: th[0] * (th[1] * X[:, 0] + th[2]) ** 2 + th[3] * (th[4] * X[:, 0] + th[5]) ** 2,
    "relu_no_bias_1d (finite, rank 2)": lambda X, th: th[0] * np.maximum(th[1] * X[:, 0], 0) + th[2] * np.maximum(th[3] * X[:, 0], 0),
    "relu_with_bias (infinite)": lambda X, th: th[0] * np.maximum(th[1] * X[:, 0] + th[2], 0) + th[3] * np.maximum(th[4] * X[:, 0] + th[5], 0),
    "tanh (infinite)": lambda X, th: th[0] * np.tanh(th[1] * X[:, 0] + th[2]) + th[3] * np.tanh(th[4] * X[:, 0] + th[5]),
}
rank_table = {}
for name, m in models.items():
    rank_table[name] = {npts: centred_rank(loss_matrix(m, npts)) for npts in (10, 20, 40, 80, 160)}
res["a_loss_span_numerical_rank_vs_n_points"] = rank_table


# numerical (epsilon-)rank of the tanh loss span: infinite in exact arithmetic, but the spectrum decays fast on a
# bounded domain, so an approximate additive state of moderate size exists (do not understate Thm 1 either)
def loss_matrix_scaled(model, n_pts, scale, n_theta=600, seed=0):
    r = np.random.default_rng(seed)
    X = r.uniform(-2, 2, size=(n_pts, 1)); Y = r.normal(size=n_pts)
    TH = scale * r.normal(size=(n_theta, 6))
    return np.stack([(Y - model(X, th)) ** 2 for th in TH], 1)


eps_rank = {}
for scale in (1.0, 5.0):
    L = loss_matrix_scaled(models["tanh (infinite)"], 320, scale)
    Lc = L - L.mean(axis=1, keepdims=True)
    sv = np.linalg.svd(Lc, compute_uv=False)
    eps_rank["theta_scale_%g" % scale] = {"tol_%g" % t: int((sv > t * sv[0]).sum()) for t in (1e-3, 1e-6, 1e-9, 1e-12)}
res["a_tanh_epsilon_rank_320pts_600thetas"] = eps_rank

# ---------------------------------------------------------------- (b) non-quadratic losses with finite additive state
r = np.random.default_rng(1)
dX = 3
Xg = r.normal(size=(500, dX)); yg = Xg @ np.array([1.0, -2.0, 0.5]) + 0.7 * r.normal(size=500)
A2, b2, yy2, n2 = Xg.T @ Xg, Xg.T @ yg, yg @ yg, len(yg)
mx = 0.0
for s in range(50):
    w = r.normal(size=dX); ls = r.normal()            # ls = log sigma
    raw = np.sum(0.5 * np.log(2 * np.pi) + ls + 0.5 * (yg - Xg @ w) ** 2 * np.exp(-2 * ls))
    st = n2 * (0.5 * np.log(2 * np.pi) + ls) + 0.5 * np.exp(-2 * ls) * (yy2 - 2 * w @ b2 + w @ A2 @ w)
    mx = max(mx, abs(raw - st) / abs(raw))
res["b_gaussian_unknown_variance_NLL_rel_err_max"] = mx
# continual MLE from statistics equals joint MLE
w_hat = np.linalg.solve(A2, b2); s2_hat = (yy2 - 2 * w_hat @ b2 + w_hat @ A2 @ w_hat) / n2
w_raw = np.linalg.lstsq(Xg, yg, rcond=None)[0]; s2_raw = np.mean((yg - Xg @ w_raw) ** 2)
res["b_gaussian_unknown_variance_MLE_diff"] = float(max(np.abs(w_hat - w_raw).max(), abs(s2_hat - s2_raw)))
yp = r.poisson(3.0, size=400)
mxp = 0.0
for th in r.normal(size=50):
    raw = np.sum(np.exp(th) - yp * th)
    st = len(yp) * np.exp(th) - yp.sum() * th
    mxp = max(mxp, abs(raw - st) / abs(raw))
res["b_poisson_NLL_rel_err_max_(state=(n,sum y))"] = mxp
# quartic loss: (y - w.x)^4 = sum over 4th-order moments; state = sum of degree-4 tensor products of [x, y]
Xq = r.normal(size=(300, 2)); yq = Xq @ np.array([0.5, -1.0]) + r.normal(size=300)
Zq = np.concatenate([Xq, yq[:, None]], 1)                       # z = (x, y); loss = (e.z)^4 with e = (-w, 1)
T4 = np.einsum("ni,nj,nk,nl->ijkl", Zq, Zq, Zq, Zq)
mxq = 0.0
for s in range(50):
    w = r.normal(size=2); e = np.concatenate([-w, [1.0]])
    raw = np.sum((yq - Xq @ w) ** 4)
    st = np.einsum("ijkl,i,j,k,l->", T4, e, e, e, e)
    mxq = max(mxq, abs(raw - st) / abs(raw))
res["b_quartic_loss_rel_err_max_(state=4th-order moments, 15 distinct numbers for d=2)"] = mxq


# ---------------------------------------------------------------- (c) integer multiplicities: power sums are exact
def power_sums(x, N):
    return np.array([np.sum(x ** k) for k in range(1, N + 1)])


def from_power_sums(p, m):
    """recover m numbers from their first m power sums (Newton identities)."""
    e = [1.0]
    for k in range(1, m + 1):
        e.append(sum((-1) ** (i - 1) * e[k - i] * p[i - 1] for i in range(1, k + 1)) / k)
    coeffs = [(-1) ** k * e[k] for k in range(m + 1)]
    return np.sort(np.roots(coeffs).real)


rc = np.random.default_rng(3)
Npts = 6
xpos, xneg = rc.uniform(-1, 1, Npts), rc.uniform(-1, 1, Npts)
state = np.concatenate([power_sums(xpos, Npts), power_sums(xneg, Npts)])      # additive, continuous, dim 2N
rpos, rneg = from_power_sums(state[:Npts], Npts), from_power_sums(state[Npts:], Npts)
mxl = 0.0
for th in rc.normal(size=(50, 2)):
    raw = np.sum(np.log1p(np.exp(-(th[0] * xpos + th[1])))) + np.sum(np.log1p(np.exp(th[0] * xneg + th[1])))
    st = np.sum(np.log1p(np.exp(-(th[0] * rpos + th[1])))) + np.sum(np.log1p(np.exp(th[0] * rneg + th[1])))
    mxl = max(mxl, abs(raw - st) / abs(raw))
res["c_logistic_from_2N_power_sums_rel_err_max (N=6 per class, integer multiplicities)"] = mxl

verdict = {
    "X1_Thm1": "correct as stated (real non-negative weights, state dimension independent of N)",
    "X1_Cor2_title": "overbroad: quadratic-activation nets with trainable hidden weights+biases have a finite exact "
                     "additive state (part a); bias-free 1-D ReLU has separation rank 2; the proof covers tanh only",
    "X1_F7": "wrong as stated: non-quadratic losses with finite span exist (part b)",
    "X1_Thm1_hypotheses": "with integer multiplicities and N-dependent dimension, power sums are exact for any loss (part c)",
}
res["verdict"] = verdict
with open(OUT + ".json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
