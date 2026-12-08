"""Checks for Thm 2.1 (exact preservation in linear-in-parameter models iff update rows lie in
null(Phi_old); projector computable from the d x d covariance alone; preservation extends to span),
Prop 3.1 (saturation of free directions) and Thm 3.2 (zero-forgetting reachability == consistency of the
stacked system; expansion restores reachability)."""
import numpy as np
from common import check, info, finish, rng

R = rng(2)
d, k = 40, 3
W = R.normal(size=(d, k))                      # predictor y = W^T phi


def proj_from_cov(C, rtol=1e-10):
    """orthogonal projector onto range(C) using only the covariance C = Phi^T Phi"""
    s, U = np.linalg.eigh(C)
    keep = s > rtol * s.max()
    Ur = U[:, keep]
    return Ur @ Ur.T, keep.sum()


# ---- Thm 2.1
n_old = 25
Phi = R.normal(size=(n_old, d))
C = Phi.T @ Phi
Pr, r = proj_from_cov(C)
Q = np.eye(d) - Pr                              # projector onto null(Phi)
dW = Q @ R.normal(size=(d, k)) * 5.0            # arbitrary update, projected
old_change = np.abs(Phi @ (W + dW) - Phi @ W).max()
check("T2.1a", "linear model: update with columns in null(Phi_old) preserves all old outputs", float(old_change),
      "< 1e-11 (fp only)", old_change < 1e-11)
Xspan = R.normal(size=(100, n_old)) @ Phi       # unseen inputs whose features lie in span(old features)
span_change = np.abs(Xspan @ dW).max() / np.abs(Xspan @ W).max()
check("T2.1b", "preservation extends to every input with phi(x) in span(old features)", float(span_change),
      "rel < 1e-11", span_change < 1e-11)
Xgen = R.normal(size=(100, d))
gen_change = np.abs(Xgen @ dW).max()
check("T2.1c", "...but not to generic inputs outside the span", float(gen_change), "> 1e-2", gen_change > 1e-2)
dW_bad = R.normal(size=(d, k)) * 1e-6
viol = np.abs(Phi @ dW_bad).max()
check("T2.1d", "converse: any update with a component outside null(Phi) changes some old output", float(viol),
      "> 0", viol > 0)
Pr_data = Phi.T @ np.linalg.pinv(Phi.T)
check("T2.1e", "covariance-derived projector == data-derived projector (range(Phi^T Phi)=range(Phi^T))",
      float(np.abs(Pr - Pr_data).max()), "< 1e-10", np.abs(Pr - Pr_data).max() < 1e-10)

# ---- Prop 3.1 saturation: n_t = 6 samples / task, generic features
ranks = []
Phis = []
for t in range(12):
    Phis.append(R.normal(size=(6, d)))
    ranks.append(int(np.linalg.matrix_rank(np.vstack(Phis))))
expected = [min(d, 6 * (t + 1)) for t in range(12)]
check("P3.1", "free dims d - rank = d - min(d, sum n_t) for generic features", f"ranks={ranks}",
      f"== {expected}", ranks == expected)

# ---- Thm 3.2 reachability: after saturation, random new targets unreachable; consistent ones reachable


def null_basis(C, rtol=1e-10):
    s, U = np.linalg.eigh(C)
    return U[:, s <= rtol * max(s.max(), 1e-300)]


def null_update(Phi_old, W0, Phi_new, Y_new):
    """min-norm dW in null(Phi_old) minimising ||Phi_new (W0+dW) - Y_new||"""
    N = null_basis(Phi_old.T @ Phi_old)          # explicit orthonormal basis of null(Phi_old)
    if N.shape[1] == 0:
        return np.zeros_like(W0)
    M = np.linalg.lstsq(Phi_new @ N, Y_new - Phi_new @ W0, rcond=None)[0]
    return N @ M


def consistent(Phi_old, Y_oldpred, Phi_new, Y_new):
    S = np.vstack([Phi_old, Phi_new]); T = np.vstack([Y_oldpred, Y_new])
    Wls = np.linalg.lstsq(S, T, rcond=None)[0]
    return np.abs(S @ Wls - T).max() < 1e-8


Wtrue = R.normal(size=(d, k))
ok_pred = True
for case in ["pre-sat random", "post-sat random", "post-sat consistent"]:
    if case == "pre-sat random":
        Po = np.vstack(Phis[:3])                 # rank 18 < 40
    else:
        Po = np.vstack(Phis)                     # rank 40 = d (saturated)
    W0 = np.linalg.lstsq(Po, Po @ Wtrue, rcond=None)[0] if case.endswith("consistent") else W
    Pn = R.normal(size=(6, d))
    Yn = Pn @ Wtrue if case.endswith("consistent") else R.normal(size=(6, k))
    dWr = null_update(Po, W0, Pn, Yn)
    new_err = np.abs(Pn @ (W0 + dWr) - Yn).max()
    old_chg = np.abs(Po @ dWr).max()
    pred = consistent(Po, Po @ W0, Pn, Yn)
    ok_pred &= (pred == (new_err < 1e-8)) and old_chg < 1e-9
    info(f"{case}: consistent={pred}, new-task residual={new_err:.2e}, old change={old_chg:.2e}")
check("T3.2", "null-space learning fits new task exactly iff stacked system (old preds, new targets) consistent",
      "3 cases (see INFO)", "prediction matches outcome; old change < 1e-9", ok_pred)

# expansion: append d2 new features that are zero on all old inputs -> reachable again
d2 = 6
Po = np.vstack(Phis)
Pn = R.normal(size=(6, d)); Yn = R.normal(size=(6, k))
Po_x = np.hstack([Po, np.zeros((Po.shape[0], d2))])
Pn_x = np.hstack([Pn, R.normal(size=(6, d2))])
W_x = np.vstack([W, np.zeros((d2, k))])
Nx = null_basis(Po_x.T @ Po_x)
dWx = Nx @ np.linalg.lstsq(Pn_x @ Nx, Yn - Pn_x @ W_x, rcond=None)[0]
check("T3.3", "expansion by d2 >= n_new features vanishing on old inputs restores exact reachability",
      f"new resid={np.abs(Pn_x @ (W_x + dWx) - Yn).max():.1e}, old chg={np.abs(Po_x @ dWx).max():.1e}",
      "both < 1e-9", np.abs(Pn_x @ (W_x + dWx) - Yn).max() < 1e-9 and np.abs(Po_x @ dWx).max() < 1e-9)
finish()
