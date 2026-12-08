"""R2-NUM check on X1 Theorem 1 / Corollaries 1-2 / F7: scope of the additive-sufficiency theorem.

Run (from research root):
  taskset -c 48 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    /workspace/venvs/clr/bin/python reviews/R2/checks/R2-NUM_on_X1_theorem_scope.py

Parts
 A  F7 says "Non-quadratic losses ... have no finite additive statistic (Theorem 1)". Counterexamples that are
    NOT squared loss in theta but have a finite loss span, hence (by Theorem 1 itself) an exact additive state:
    A1 Gaussian linear model with unknown noise variance, theta=(w, v): l = 0.5 log v + (y - w.phi)^2/(2v)
    A2 quartic loss (y - w.phi)^4 (state = moment tensors up to order 4)
 B  numerical rank of the loss matrix [l(theta_j; d_i)] (mod constants) as the number of data points grows:
    finite-span losses saturate, logistic / tanh-unit losses keep growing (supports Theorem 1), but their
    eps-rank grows only slowly -> approximate sufficiency is cheap (scope point the proposal omits)
 C  approximate additive state for logistic regression (Chebyshev polynomial of softplus, PASS-GLM-type idea):
    objective and argmin error vs state dimension
 D  "iff" is about objective-exactness, not about reproducing the joint ERM solution: cosh losses have infinite
    span but every dataset's minimiser is 0 (0-dim state suffices for ERM equivalence)
 E  Corollary 2 needs an infinite input domain: on a finite alphabet (discrete states, quantised inputs) a
    trainable tanh network HAS an exact finite additive state (per-input counts and target sums, dim 2K+1),
    for every future dataset on that alphabet.
"""
import itertools
import json
import os
import time

import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import minimize

t0 = time.time()
rng = np.random.default_rng(20261208)
OUT = {}


def rel(a, b):
    return float(abs(a - b) / max(abs(b), 1e-300))


# ---------------------------------------------------------------- A1 heteroscedastic Gaussian NLL
p = 4
def feats(X):
    return np.concatenate([np.ones((len(X), 1)), X], 1)

def nll_raw(theta, Phi, y):
    w, logv = theta[:-1], theta[-1]
    v = np.exp(logv)
    r = y - Phi @ w
    return 0.5 * len(y) * logv + 0.5 * float(r @ r) / v

def stat(Phi, y):
    return dict(A=Phi.T @ Phi, b=Phi.T @ y, c=float(y @ y), n=len(y))

def add(S1, S2):
    return dict(A=S1["A"] + S2["A"], b=S1["b"] + S2["b"], c=S1["c"] + S2["c"], n=S1["n"] + S2["n"])

def nll_stat(theta, S):
    w, logv = theta[:-1], theta[-1]
    v = np.exp(logv)
    return 0.5 * S["n"] * logv + 0.5 * (S["c"] - 2 * w @ S["b"] + w @ S["A"] @ w) / v

worst = 0.0
argmin_err = 0.0
for trial in range(20):
    X1 = rng.normal(size=(300, p - 1)); y1 = X1 @ rng.normal(size=p - 1) + rng.normal(scale=0.7, size=300)
    X2 = rng.normal(size=(150, p - 1)) + 1.0; y2 = np.sin(X2[:, 0]) + rng.normal(scale=0.3, size=150)  # "future" data
    P1, P2 = feats(X1), feats(X2)
    S = add(stat(P1, y1), stat(P2, y2))
    Pall, yall = np.vstack([P1, P2]), np.concatenate([y1, y2])
    for _ in range(20):
        th = np.concatenate([rng.normal(size=p), [rng.normal()]])
        worst = max(worst, rel(nll_stat(th, S), nll_raw(th, Pall, yall)))
    th0 = np.zeros(p + 1)
    m1 = minimize(nll_raw, th0, args=(Pall, yall), method="BFGS", options={"gtol": 1e-10})
    m2 = minimize(nll_stat, th0, args=(S,), method="BFGS", options={"gtol": 1e-10})
    argmin_err = max(argmin_err, float(np.max(np.abs(m1.x - m2.x))))
OUT["A1_gaussian_unknown_variance"] = {
    "loss": "0.5 log v + (y - w.phi)^2 / (2 v), theta=(w, log v): not a squared loss in theta",
    "state": "A=sum phi phi^T, b=sum phi y, c=sum y^2, n  (dim p(p+1)/2 + p + 2)",
    "max_rel_objective_err_over_400_theta": worst, "max_abs_argmin_diff_BFGS": argmin_err,
    "verdict": "exact finite additive state for a non-quadratic loss (F7 overbroad; Theorem 1 itself allows it)"}

# ---------------------------------------------------------------- A2 quartic loss
p = 3
def quartic_raw(w, Phi, y):
    return float(np.sum((y - Phi @ w) ** 4))

def quartic_stat(Phi, y):
    # sum over samples of moments: M[k] = sum y^(4-k) phi^{(x)k}, k=0..4
    return [np.sum(y ** 4), np.einsum("n,ni->i", y ** 3, Phi), np.einsum("n,ni,nj->ij", y ** 2, Phi, Phi),
            np.einsum("n,ni,nj,nk->ijk", y, Phi, Phi, Phi), np.einsum("ni,nj,nk,nl->ijkl", Phi, Phi, Phi, Phi)]

def quartic_from_stat(w, M):
    # (y - s)^4 = y^4 - 4 y^3 s + 6 y^2 s^2 - 4 y s^3 + s^4,  s = w.phi
    return float(M[0] - 4 * M[1] @ w + 6 * w @ M[2] @ w - 4 * np.einsum("ijk,i,j,k", M[3], w, w, w)
                 + np.einsum("ijkl,i,j,k,l", M[4], w, w, w, w))

worst = 0.0; amin = 0.0
for trial in range(20):
    Phi = feats(rng.normal(size=(400, p - 1))); y = Phi @ rng.normal(size=p) + rng.standard_t(3, size=400) * 0.3
    PhiF = feats(rng.normal(size=(100, p - 1)) * 2); yF = rng.normal(size=100)
    M = [a + b for a, b in zip(quartic_stat(Phi, y), quartic_stat(PhiF, yF))]
    Pa, ya = np.vstack([Phi, PhiF]), np.concatenate([y, yF])
    for _ in range(20):
        w = rng.normal(size=p)
        worst = max(worst, rel(quartic_from_stat(w, M), quartic_raw(w, Pa, ya)))
    m1 = minimize(quartic_raw, np.zeros(p), args=(Pa, ya), method="BFGS", options={"gtol": 1e-9})
    m2 = minimize(quartic_from_stat, np.zeros(p), args=(M,), method="BFGS", options={"gtol": 1e-9})
    amin = max(amin, float(np.max(np.abs(m1.x - m2.x))))
OUT["A2_quartic_loss"] = {"loss": "(y - w.phi)^4", "state_dim_p3": int(1 + 3 + 6 + 10 + 15),
                          "max_rel_objective_err": worst, "max_abs_argmin_diff_BFGS": amin,
                          "verdict": "exact finite additive state for a non-quadratic loss"}

# ---------------------------------------------------------------- B numerical rank of loss matrices
def loss_matrix(kind, n, m=600, p=3):
    """rows: data points, cols: parameter samples (theta in a ball of radius 2); centred over theta
    (mod constants means removing each row's constant component: we centre rows AND add nothing else)."""
    r = np.random.default_rng(7)
    TH = r.normal(size=(m, p)); TH *= (2.0 * r.uniform(size=(m, 1)) ** (1 / p)) / np.linalg.norm(TH, axis=1, keepdims=True)
    X = r.normal(size=(n, p - 1)); Phi = feats(X)
    y = r.choice([-1.0, 1.0], size=n) if kind == "logistic" else r.normal(size=n)
    S = Phi @ TH.T  # n x m
    if kind == "squared":
        L = (y[:, None] - S) ** 2
    elif kind == "quartic":
        L = (y[:, None] - S) ** 4
    elif kind == "logistic":
        L = np.logaddexp(0.0, -y[:, None] * S)
    elif kind == "tanh_unit":  # h(x; a, v) = a tanh(v x), scalar x, theta=(a, v) taken from TH[:, :2]
        x = r.uniform(0.1, 3.0, size=n)
        L = (y[:, None] - TH[None, :, 0] * np.tanh(x[:, None] * TH[None, :, 1])) ** 2
    L = L - L.mean(1, keepdims=True)  # mod constants
    return L

rank_rows = []
for kind in ["squared", "quartic", "logistic", "tanh_unit"]:
    for n in [10, 40, 160, 640]:
        L = loss_matrix(kind, n)
        s = np.linalg.svd(L, compute_uv=False)
        s = s / s[0]
        rank_rows.append({"loss": kind, "n_points": n,
                          "rank_1e-12": int(np.sum(s > 1e-12)), "rank_1e-8": int(np.sum(s > 1e-8)),
                          "rank_1e-4": int(np.sum(s > 1e-4))})
OUT["B_numerical_rank_of_loss_span"] = {
    "note": "p=3 (bias + 2 inputs), theta in ball radius 2, 600 theta samples; theoretical span dims mod constants: "
            "squared 9 (p(p+3)/2), quartic 34 (=C(p+4,4)-1), logistic infinite, tanh unit infinite",
    "rows": rank_rows}

# ---------------------------------------------------------------- C approximate additive state for logistic loss
p = 3
Xtr = rng.normal(size=(2000, p - 1)); Phi = feats(Xtr)
wtrue = np.array([0.3, 1.2, -0.8])
ytr = np.where(rng.uniform(size=2000) < 1 / (1 + np.exp(-Phi @ wtrue)), 1.0, -1.0)
lam = 1.0
def logi_raw(w):
    return float(np.sum(np.logaddexp(0.0, -ytr * (Phi @ w)))) + 0.5 * lam * w @ w
w_star = minimize(logi_raw, np.zeros(p), method="BFGS", options={"gtol": 1e-10}).x
R = float(np.max(np.abs(Phi @ w_star))) * 1.5 + 1.0  # interval covering the margins near the optimum
crow = []
for deg in [2, 4, 6, 8, 12]:
    xs = np.cos(np.pi * (np.arange(400) + 0.5) / 400) * R
    coef = C.chebfit(xs / R, np.logaddexp(0.0, xs), deg)
    pc = C.cheb2poly(coef)  # power coefficients in (s/R)
    # additive state: T_k = sum_i (-y_i)^k phi_i^{(x)k} / R^k  for k = 0..deg  (symmetric tensors)
    # evaluate objective through the state: sum_k pc_k * <T_k, w^{(x)k}>
    m_i = -ytr[:, None] * Phi  # (n, p)
    def approx_obj(w, pc=pc):
        s = (m_i @ w) / R
        # this sum equals sum_k pc_k <T_k, w^k> exactly (power sums of a linear form)
        return float(np.sum(np.polynomial.polynomial.polyval(s, pc))) + 0.5 * lam * w @ w
    errs = []
    for _ in range(200):
        w = w_star + rng.normal(scale=0.5, size=p)
        if np.max(np.abs(Phi @ w)) > R:
            continue
        errs.append(abs(approx_obj(w) - logi_raw(w)) / logi_raw(w))
    # unconstrained global minimisation of the polynomial surrogate (it may be unbounded below outside [-R, R])
    wa = minimize(approx_obj, np.zeros(p), method="BFGS", options={"gtol": 1e-10}).x
    # constrained to the region where the surrogate is valid: ||w|| <= rho with rho * max||phi|| <= R
    # (max||phi|| is a max-semilattice statistic: mergeable and order-invariant but not additive)
    rho = R / float(np.max(np.linalg.norm(Phi, axis=1)))
    # box inscribed in the ball (L-BFGS-B handles boxes reliably; SLSQP diverged on the unbounded surrogate)
    bx = rho / np.sqrt(p)
    wc = minimize(approx_obj, np.zeros(p), method="L-BFGS-B", bounds=[(-bx, bx)] * p,
                  options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 2000}).x
    dim = sum(len(list(itertools.combinations_with_replacement(range(p), k))) for k in range(deg + 1))
    crow.append({"degree": deg, "state_dim(sym. tensors)": dim, "max_rel_objective_err_near_opt": float(max(errs)),
                 "argmin_abs_err_unconstrained": float(np.max(np.abs(wa - w_star))),
                 "argmin_abs_err_constrained_to_box_in_valid_region": float(np.max(np.abs(wc - w_star))),
                 "w_star_norm": float(np.linalg.norm(w_star)), "rho": rho})
OUT["C_logistic_polynomial_approximate_state"] = {
    "setup": "n=2000, p=3, ridge 1.0, Chebyshev fit of softplus on [-R, R], R=%.2f" % R, "rows": crow,
    "verdict": "no exact finite state (Theorem 1), but a finite additive state of dimension O(p^deg) approximates the "
               "objective (and, constrained to the validity region, its minimiser) to controllable accuracy; the "
               "surrogate is only valid on a bounded region (unconstrained minimisation can escape)"}

# ---------------------------------------------------------------- D ERM equivalence without objective exactness
xs = rng.uniform(0.2, 3.0, size=200)
th = np.linspace(-1, 1, 801)
Lc = np.cosh(np.outer(xs, th)) - 1.0
Lc = Lc - Lc.mean(1, keepdims=True)
sv = np.linalg.svd(Lc, compute_uv=False); sv /= sv[0]
amins = []
for _ in range(200):
    idx = rng.choice(200, size=rng.integers(1, 50)); wts = rng.uniform(0, 5, size=len(idx))
    obj = lambda t: float(np.sum(wts * (np.cosh(xs[idx] * t) - 1.0)))
    amins.append(abs(minimize(lambda v: obj(v[0]), [0.7], method="BFGS").x[0]))
OUT["D_erm_vs_objective_exactness"] = {
    "loss": "cosh(x*theta) - 1, x in [0.2, 3]",
    "numerical_rank_1e-12_of_200_losses": int(np.sum(sv > 1e-12)),
    "max_abs_argmin_over_200_random_weighted_datasets": float(max(amins)),
    "verdict": "the cosh(x theta) for distinct x are linearly independent (distinct exponentials), so the exact span is "
               "infinite (its numerical rank on |theta|<=1 is small because the functions are analytic), yet every "
               "weighted dataset's minimiser is 0: a 0-dim state reproduces joint ERM for every future dataset. "
               "Theorem 1's 'iff' is for objective-exactness only."}

# ---------------------------------------------------------------- E finite alphabet: exact state for a tanh network
K = 12
alphabet = np.linspace(-2, 2, K)
def net(theta, x):  # 1-16-1 tanh network, all weights trainable
    W1, b1, W2, b2 = theta[:16], theta[16:32], theta[32:48], theta[48]
    return np.tanh(np.outer(x, W1) + b1) @ W2 + b2

def obj_raw(theta, x, y, w):
    return float(np.sum(w * (y - net(theta, x)) ** 2))

def hist_state(x, y, w):
    k = np.searchsorted(alphabet, x)
    n = np.bincount(k, weights=w, minlength=K); s = np.bincount(k, weights=w * y, minlength=K)
    return n, s, float(np.sum(w * y * y))

def obj_state(theta, st):
    n, s, c = st
    h = net(theta, alphabet)
    return float(np.sum(n * h * h) - 2 * np.sum(s * h) + c)

worst = 0.0
for _ in range(50):
    N = int(rng.integers(50, 500))
    x = alphabet[rng.integers(0, K, size=N)]; y = np.sin(2 * x) + rng.normal(scale=0.3, size=N)
    w = rng.uniform(0, 2, size=N)
    xf = alphabet[rng.integers(0, K, size=100)]; yf = rng.normal(size=100); wf = np.ones(100)
    st1, st2 = hist_state(x, y, w), hist_state(xf, yf, wf)
    st = (st1[0] + st2[0], st1[1] + st2[1], st1[2] + st2[2])
    for _ in range(10):
        theta = rng.normal(size=49)
        worst = max(worst, rel(obj_state(theta, st), obj_raw(theta, np.concatenate([x, xf]), np.concatenate([y, yf]),
                                                             np.concatenate([w, wf]))))
OUT["E_finite_alphabet_tanh_network"] = {
    "setup": "1-16-1 tanh MLP (49 trainable parameters), inputs from a K=12 letter alphabet, real weights",
    "state": "per-letter weighted count, per-letter weighted target sum, sum w y^2 (dim 2K+1 = 25)",
    "max_rel_objective_err_over_500_theta": worst,
    "verdict": "Corollary 2 ('trainable hidden units admit no finite exact additive state') holds only for infinite "
               "input domains; the general statement is dim(state) >= dim span of losses over the REACHABLE inputs, "
               "which for recurrent discrete inputs can be far below the raw log"}


# ---------------------------------------------------------------- F approximate finite additive state for a tanh unit
# h(x; a, v) = a tanh(v x): infinite exact span (Corollary 2). Build a k-dim additive state from k pivot data points
# (pivoted QR on the loss matrix over a theta design), coefficients c(d) by least squares on the theta design;
# L_D(theta) ~= sum_j S_j l(theta; d_j) + S_0, S = sum_i c(d_i). Test on NEW datasets at NEW theta in the region.
from scipy.linalg import qr as _qr
rr = np.random.default_rng(11)
def tanh_loss(theta, x, y):  # theta (m,2); returns (n, m)
    return (y[:, None] - theta[None, :, 0] * np.tanh(x[:, None] * theta[None, :, 1])) ** 2
def ball(m, r):
    T = rr.normal(size=(m, 2)); return T * (r * rr.uniform(size=(m, 1)) ** 0.5) / np.linalg.norm(T, axis=1, keepdims=True)
TH = ball(1500, 2.0)
xc = rr.uniform(0.1, 3.0, size=3000); yc = rr.normal(scale=1.5, size=3000)
Lc = tanh_loss(TH, xc, yc)
Lc1 = np.concatenate([Lc, np.ones((1, TH.shape[0]))], 0)  # constant row (mod constants)
_, _, piv = _qr(Lc1.T, pivoting=True, mode="economic")
frows = []
for k in [8, 16, 24, 32, 48]:
    sel = piv[:k]
    if len(Lc1) - 1 not in sel:
        sel = np.concatenate([sel, [len(Lc1) - 1]])
    Bm = Lc1[sel]  # (k', m) reference loss functions sampled on TH
    pinv = np.linalg.pinv(Bm.T, rcond=1e-13)
    def coeffs(x, y):
        return (pinv @ tanh_loss(TH, x, y).T).T  # (n, k')
    TH2 = ball(400, 2.0)
    def ref_at(theta):
        xs_ = np.concatenate([xc, [0.0]]); ys_ = np.concatenate([yc, [0.0]])
        Lr = tanh_loss(theta, xs_[sel[sel < len(xc)]], ys_[sel[sel < len(xc)]])
        rows_ = []
        it = iter(Lr)
        for j in sel:
            rows_.append(next(it) if j < len(xc) else np.ones(theta.shape[0]))
        return np.array(rows_)
    errs = []
    for _ in range(10):
        n_ = int(rr.integers(200, 2000))
        x = rr.uniform(0.1, 3.0, size=n_); y = rr.normal(scale=1.5, size=n_)
        S = coeffs(x, y).sum(0)
        approx = S @ ref_at(TH2)
        exact = tanh_loss(TH2, x, y).sum(0)
        errs.append(float(np.max(np.abs(approx - exact)) / np.max(np.abs(exact))))
    frows.append({"state_dim": int(len(sel)), "max_rel_objective_err_new_data_new_theta": max(errs)})
OUT["F_tanh_unit_approximate_additive_state"] = {
    "setup": "h(x;a,v)=a tanh(v x), x in [0.1,3], theta=(a,v) in disc radius 2, y ~ N(0,1.5^2); pivots from 3000 "
             "candidate points, coefficients fitted on 1500 theta samples, evaluated on 400 fresh theta and fresh datasets",
    "rows": frows,
    "verdict": "Corollary 2 is exact-arithmetic only: on a bounded parameter region a tanh unit's losses have small "
               "numerical rank, so a bounded additive state reproduces the joint objective for every future dataset "
               "to near machine precision; the obstruction is the growth of eps-rank with parameter dimension, not "
               "nonlinearity per se"}

OUT["cpu_seconds"] = time.process_time()
OUT["wall_seconds"] = time.time() - t0
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "R2-NUM_on_X1_theorem_scope.json"), "w") as f:
    json.dump(OUT, f, indent=1)
print(json.dumps(OUT, indent=1))
