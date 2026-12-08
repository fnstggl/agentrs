"""C01 - Continual linear regression (Peng, Giampouras & Vidal 2023, Sec. 3.1.2).

Reproduces the ICL implementation of Proposition 5 (store (w_t, K_t): particular solution + orthonormal basis of
the intersection of null spaces) and checks:
  (a) Prop. 1 (sufficiency): w_t solves every task seen so far (noise-free, Assumption 1 holds).
  (b) range(K_t) = null([X_1;...;X_t]) and dim K_t = n - rank.
  (c) Prop. 4 (ICL = multitask learner): min-norm point of K_t = min-norm minimiser of sum_i alpha_i L_i.
  (d) Dual (row-space) representation gives the identical iterate (ICL-EXT Q2: CLR update = CMF on rows).
  (e) Prop. 8/9 (OGD = GD on the ICL objective), iterate-by-iterate; and the [THM-ours] "error freezing" property:
      with inexact OGD, every old task's fitted outputs X_i w are preserved EXACTLY after task i.
  (f) [THM-ours] bound sqrt(L_t) <= sqrt(c_t) + ||X_t (I-KK^T) e|| when the particular solution is off by e.
  (g) Example 1 (Past = Present): parallel non-intersecting tasks -> ICL stuck on task 1; skew case -> regret.
  (h) [THM-ours] positive *population* backward transfer with the min-norm selection rule.
  (i) Long horizon (1000 rank-1 tasks, saturating rank 250 in R^300): orthonormality drift and residuals.
  (j) Storage accounting.
"""
import sys
import time
import numpy as np
from _common import report, summary, null_basis, orth, subspace_dist, pinv_abs

rng = np.random.default_rng(20261208)


def icl_step(w, K, X, y, tol_rel=1e-10):
    """One ICL step for CLR (Prop. 5): min_a ||X (w + K a) - y||, K_new = K null(X K).
    Rank decisions use an absolute tolerance tied to ||X||_2 (see pinv_abs)."""
    if K.shape[1] == 0:
        return w, K
    tol = tol_rel * max(X.shape) * np.linalg.norm(X, 2)
    Xb = X @ K
    a = pinv_abs(Xb, tol) @ (y - X @ w)
    return w + K @ a, K @ null_basis(Xb, abs_tol=tol)


def icl_step_dual(w, Q, X, y, tol_rel=1e-10):
    """Same step in the dual representation: Q = orthonormal basis of the protected row space."""
    n = X.shape[1]
    P = np.eye(n) - Q @ Q.T
    Z = X @ P
    delta = np.linalg.pinv(Z, rcond=1e-10) @ (y - X @ w)
    Qn = orth(np.hstack([Q, P @ X.T]), tol_rel)
    return w + delta, Qn


# ---------------------------------------------------------------- (a)-(d)
n, T, m = 60, 8, 5
w_star = rng.standard_normal(n)
Xs = [rng.standard_normal((m, n)) for _ in range(T)]
ys = [X @ w_star for X in Xs]
w, K = np.zeros(n), np.eye(n)
wd, Q = np.zeros(n), np.zeros((n, 0))
worst_res, worst_sub, worst_dual = 0.0, 0.0, 0.0
for t in range(T):
    w, K = icl_step(w, K, Xs[t], ys[t])
    wd, Q = icl_step_dual(wd, Q, Xs[t], ys[t])
    S = np.vstack(Xs[: t + 1])
    worst_res = max(worst_res, max(np.linalg.norm(Xs[i] @ w - ys[i]) / np.linalg.norm(ys[i]) for i in range(t + 1)))
    Nstack = null_basis(S)
    worst_sub = max(worst_sub, subspace_dist(K, Nstack))
    worst_dual = max(worst_dual, np.linalg.norm(w - wd) / np.linalg.norm(w), subspace_dist(K, null_basis(Q.T)) if Q.shape[1] < n else 0.0)
report("C01a Prop.1: max relative residual of w_t on all tasks <= t (noise-free)", f"{worst_res:.2e}", "<1e-10", worst_res < 1e-10)
report("C01b range(K_t)=null(stacked X), sin(max principal angle)", f"{worst_sub:.2e}", "<1e-10, dims equal", worst_sub < 1e-10)
report("C01b dim K_T", K.shape[1], f"n - rank = {n - np.linalg.matrix_rank(np.vstack(Xs))}", K.shape[1] == n - np.linalg.matrix_rank(np.vstack(Xs)))
alphas = rng.uniform(0.1, 10, T)
Sw = np.vstack([np.sqrt(a) * X for a, X in zip(alphas, Xs)])
yw = np.concatenate([np.sqrt(a) * y for a, y in zip(alphas, ys)])
w_mt = np.linalg.pinv(Sw) @ yw
w_minnorm_K = w - K @ (K.T @ w)
d4 = np.linalg.norm(w_mt - w_minnorm_K) / np.linalg.norm(w_mt)
report("C01c Prop.4: min-norm point of K_T vs min-norm multitask minimiser (random alpha)", f"{d4:.2e}", "<1e-10", d4 < 1e-10)
report("C01d dual row-space representation == primal (iterate + subspace)", f"{worst_dual:.2e}", "<1e-10", worst_dual < 1e-10)

# ---------------------------------------------------------------- (e) OGD
w_prev, K_prev = np.zeros(n), np.eye(n)
for t in range(3):
    w_prev, K_prev = icl_step(w_prev, K_prev, Xs[t], ys[t])
Xt, yt = Xs[3], ys[3]
Xb = Xt @ K_prev
L = 2 * np.linalg.norm(Xb, 2) ** 2
gamma = 1.0 / L
wo, a = w_prev.copy(), np.zeros(K_prev.shape[1])
max_gap = 0.0
for k in range(2000):
    h = 2 * Xt.T @ (Xt @ wo - yt)
    wo = wo - gamma * K_prev @ (K_prev.T @ h)
    g = 2 * Xb.T @ (Xb @ a + Xt @ w_prev - yt)
    a = a - gamma * g
    max_gap = max(max_gap, np.linalg.norm(wo - (w_prev + K_prev @ a)))
res_ogd = np.linalg.norm(Xt @ wo - yt) / np.linalg.norm(yt)
report("C01e Prop.8: OGD iterate == GD on ICL objective (max gap over 2000 its)", f"{max_gap:.2e}", "<1e-10", max_gap < 1e-10)
report("C01e Prop.8: OGD converges to a common minimiser (rel. residual task 4)", f"{res_ogd:.2e}", "<1e-6", res_ogd < 1e-6)
old_res = max(np.linalg.norm(Xs[i] @ wo - ys[i]) for i in range(3))
report("C01e OGD keeps old tasks optimal when started in K_{t-1}", f"{old_res:.2e}", "<1e-10", old_res < 1e-10)

# error freezing with inexact OGD (5 iterations per task)
wv = np.zeros(n)
Kc = np.eye(n)
snap = []
for t in range(T):
    Xt, yt = Xs[t], ys[t]
    gam = 1.0 / (2 * np.linalg.norm(Xt @ Kc, 2) ** 2)
    for k in range(5):
        wv = wv - gam * Kc @ (Kc.T @ (2 * Xt.T @ (Xt @ wv - yt)))
    snap.append(Xs[t] @ wv)
    Kc = Kc @ null_basis(Xt @ Kc)
freeze = max(np.linalg.norm(Xs[i] @ wv - snap[i]) / np.linalg.norm(snap[i]) for i in range(T))
subopt = np.mean([np.linalg.norm(Xs[i] @ wv - ys[i]) / np.linalg.norm(ys[i]) for i in range(T)])
report("C01e [THM-ours] inexact OGD: old fitted outputs X_i w frozen exactly after task i", f"{freeze:.2e}", "<1e-10", freeze < 1e-10)
report("C01e   ...while the frozen state is sub-optimal (mean rel. residual)", f"{subopt:.3f}", ">0 (error is preserved, not repaired)", subopt > 1e-3)

# ---------------------------------------------------------------- (f) bound with off-K particular solution
# Task t overlaps the protected row space (3 of its 5 rows are combinations of earlier rows), so an error e of the
# particular solution outside range(K) cannot be absorbed and the bound is exercised (not trivially met).
ok_f = True
ratios = []
Xov = np.vstack([rng.standard_normal((3, 15)) @ np.vstack(Xs[:3]), rng.standard_normal((2, n))])
yov = Xov @ w_star
for trial in range(50):
    e = rng.standard_normal(n) * 0.3
    wt = w_prev + e
    tol = 1e-10 * max(Xov.shape) * np.linalg.norm(Xov, 2)
    a = pinv_abs(Xov @ K_prev, tol) @ (yov - Xov @ wt)
    Lt = np.linalg.norm(Xov @ (wt + K_prev @ a) - yov)
    bound = 0.0 + np.linalg.norm(Xov @ (e - K_prev @ (K_prev.T @ e)))  # c_t = 0 (noise-free, Assumption 1)
    ok_f &= Lt <= bound + 1e-9
    ratios.append(Lt / max(bound, 1e-300))
report("C01f [THM-ours] sqrt(L_t) <= sqrt(c_t) + ||X_t(I-KK^T)e||, overlapping task (50 trials): min / max ratio",
       f"{min(ratios):.3f} / {max(ratios):.3f}", "0 < ratio <= 1", ok_f and min(ratios) > 0)

# ---------------------------------------------------------------- (g) Example 1
n2 = 10
X1 = rng.standard_normal((4, n2))
y1 = X1 @ rng.standard_normal(n2)
M = rng.standard_normal((4, 4))
X2 = M @ X1                                     # same row space -> parallel solution sets
y2 = X2 @ rng.standard_normal(n2)                # generic -> no common solution
w1, K1 = icl_step(np.zeros(n2), np.eye(n2), X1, y1)
w2, K2 = icl_step(w1, K1, X2, y2)
regret = np.linalg.norm(X2 @ w2 - y2) ** 2 - 0.0
report("Ex.1 parallel tasks: K_2 == K_1 (dimension and span)", f"dim {K1.shape[1]}->{K2.shape[1]}, sin {subspace_dist(K1, K2):.1e}", "unchanged", K2.shape[1] == K1.shape[1] and subspace_dist(K1, K2) < 1e-10)
report("Ex.1 parallel tasks: w_2 == w_1 (task 2 ignored), regret on task 2", f"|dw|={np.linalg.norm(w2 - w1):.1e}, regret={regret:.2f}", "dw=0, regret>0", np.linalg.norm(w2 - w1) < 1e-10 and regret > 1e-3)
X2s = rng.standard_normal((7, n2))               # skew: rank 4 + rank 7 > 10 -> generic empty intersection
y2s = X2s @ rng.standard_normal(n2)
w2s, K2s = icl_step(w1, K1, X2s, y2s)
c2 = np.linalg.norm(X2s @ np.linalg.lstsq(X2s, y2s, rcond=None)[0] - y2s) ** 2
reg_s = np.linalg.norm(X2s @ w2s - y2s) ** 2 - c2
forget1 = np.linalg.norm(X1 @ w2s - y1)
report("Ex.1 skew (rank 4+7>10, no A1): zero forgetting of task 1 but positive regret on task 2", f"forget={forget1:.1e}, regret={reg_s:.2f}, dim K_2={K2s.shape[1]}", "forget=0, regret>0, dim 0", forget1 < 1e-10 and reg_s > 1e-3)

# ---------------------------------------------------------------- (h) population backward transfer
n3 = 60
w_star3 = rng.standard_normal(n3)
B1 = np.linalg.qr(rng.standard_normal((n3, 15)))[0]          # task-1 input distribution lives in 15 dims
Xs3 = [rng.standard_normal((5, 15)) @ B1.T] + [rng.standard_normal((5, n3)) for _ in range(11)]
w3, K3 = np.zeros(n3), np.eye(n3)
pop = []
for t, X in enumerate(Xs3):
    w3, K3 = icl_step(w3, K3, X, X @ w_star3)
    wmn = w3 - K3 @ (K3.T @ w3)
    pop.append(float(np.linalg.norm(B1.T @ (wmn - w_star3)) ** 2))   # E_x (x^T(w-w*))^2, x = B1 z, z~N(0,I)
print("   task-1 population error along the stream:", " ".join(f"{p:.2f}" for p in pop))
report("C01h [THM-ours] task-1 population error of min-norm ICL point reaches 0 once rank = n", f"{pop[-1]:.1e}", "->0 (eventual positive population BWT)", pop[-1] < 1e-8)
# Is it monotone? Not necessarily: the ICL point moves inside null(X_1), changing predictions on unseen task-1 inputs.
n_incr, n_runs, tot_mono = 0, 200, True
for run in range(n_runs):
    ws = rng.standard_normal(n3)
    Bt = np.linalg.qr(rng.standard_normal((n3, 15)))[0]
    Xr = [rng.standard_normal((5, 15)) @ Bt.T] + [rng.standard_normal((5, n3)) for _ in range(11)]
    wr, Kr = np.zeros(n3), np.eye(n3)
    pe, te = [], []
    for X in Xr:
        wr, Kr = icl_step(wr, Kr, X, X @ ws)
        wm = wr - Kr @ (Kr.T @ wr)
        pe.append(np.linalg.norm(Bt.T @ (wm - ws)) ** 2)
        te.append(np.linalg.norm(wm - ws) ** 2)
    n_incr += any(pe[i + 1] > pe[i] * (1 + 1e-9) + 1e-12 for i in range(len(pe) - 1))
    tot_mono &= all(te[i + 1] <= te[i] + 1e-9 for i in range(len(te) - 1))
report("C01h [THM-ours] total parameter error ||w_mn - w*|| non-increasing in t (200 runs)", tot_mono, "True", tot_mono)
report("C01h [THM-ours] runs in which task-1 POPULATION error increases at some step (negative population BWT under exact ICL)",
       f"{n_incr}/{n_runs}", ">0 (possible, so ICL does not protect generalisation)", n_incr > 0)

# ---------------------------------------------------------------- (i) long horizon
def householder_null_of_row(r):
    """Orthonormal basis of the null space of a single row vector r (k,), via one Householder reflector."""
    k = r.size
    v = r.copy()
    v[0] += np.sign(r[0] if r[0] != 0 else 1.0) * np.linalg.norm(r)
    v /= np.linalg.norm(v)
    H = np.eye(k) - 2 * np.outer(v, v)
    return H[:, 1:]

n4, T4, rk = 300, 1000, 250
B = np.linalg.qr(rng.standard_normal((n4, rk)))[0]
Xl = rng.standard_normal((T4, rk)) @ B.T
wl_star = rng.standard_normal(n4)
yl = Xl @ wl_star
t0 = time.time()
for reorth in (False, True):
    wv, Kc = np.zeros(n4), np.eye(n4)
    novel = 0
    worst_orth = 0.0
    for t in range(T4):
        x = Xl[t]
        r = x @ Kc
        if np.linalg.norm(r) > 1e-9 * np.linalg.norm(x):
            novel += 1
            wv = wv + Kc @ (r * ((yl[t] - x @ wv) / (r @ r)))
            Kc = Kc @ householder_null_of_row(r)
        if reorth and t % 100 == 99:
            Kc = np.linalg.qr(Kc)[0]
        if t % 50 == 49 or t == T4 - 1:
            worst_orth = max(worst_orth, np.abs(Kc.T @ Kc - np.eye(Kc.shape[1])).max() if Kc.shape[1] else 0.0)
    res = np.abs(Xl @ wv - yl).max() / np.abs(yl).max()
    report(f"C01i 1000 rank-1 tasks in R^300 (rank 250), reorth={reorth}: novel rows / dim K / max|K^TK-I| / max rel residual",
           f"{novel} / {Kc.shape[1]} / {worst_orth:.1e} / {res:.1e}", "250 / 50 / <1e-12 / <1e-10",
           novel == rk and Kc.shape[1] == n4 - rk and worst_orth < 1e-12 and res < 1e-10)
print(f"   (long-horizon wall time {time.time() - t0:.1f}s)")

# ---------------------------------------------------------------- (j) storage
r_T = n - K.shape[1]
print(f"   storage after T={T} (n={n}, protected rank r={r_T}): primal n(1+k)={n * (1 + K.shape[1])}, dual n(1+r)={n * (1 + r_T)},"
      f" covariance+rhs n(n+1)/2+n={n * (n + 1) // 2 + n}, affine-Grassmannian dimension r(n-r+1)={r_T * (n - r_T + 1)}")
sys.exit(summary("c01_clr_icl"))
