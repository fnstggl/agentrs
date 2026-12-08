"""Checks for Section 7 (expandable analytic representations):
 T7.1  explicit counterexample: zero-padding old statistics != joint ridge (and makes the OLD point wrong);
 T7.2  zero-padding == exact joint ridge on the counterfactual history with phi_new := 0 before t0;
       == true joint iff phi_new vanishes on every pre-t0 input;
 T7.4  backfill from archive + block-Cholesky (Schur) extension == joint ridge; flop count;
 T7.5  pre-declared reservoir psi: any later feature set z = M psi gets exact joint statistics;
 T7.6  stagewise residual head: suboptimality gap == tr(d1^T S11 d1) with S11 Schur complement; == joint iff A12 = 0;
 P7.7  subsampled archive backfill: error ~ m^(-1/2)."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular, cholesky
from common import check, info, finish, rng

R = rng(14)
lam = 1e-9
# ---- T7.1 explicit counterexample
Zpre = np.array([[1.0, 1.0]]); ypre = np.array([2.0])     # (phi_old, phi_new) = (1,1) before t0
Zpost = np.array([[0.0, 1.0]]); ypost = np.array([1.0])
Zall = np.vstack([Zpre, Zpost]); yall = np.concatenate([ypre, ypost])
w_joint = np.linalg.solve(lam * np.eye(2) + Zall.T @ Zall, Zall.T @ yall)
A_pad = lam * np.eye(2); B_pad = np.zeros(2)
A_pad[0, 0] += Zpre[0, 0] ** 2; B_pad[0] += Zpre[0, 0] * ypre[0]        # old stats known only for phi_old
A_pad += Zpost.T @ Zpost; B_pad += Zpost.T @ ypost
w_pad = np.linalg.solve(A_pad, B_pad)
info(f"joint w={w_joint.round(6)}, zero-padded w={w_pad.round(6)}; prediction on old point: joint {Zpre@w_joint}, padded {Zpre@w_pad}")
check("T7.1", "zero-padding counterexample: joint (1,1) vs padded (2,1); old-point prediction 2 vs 3",
      f"{w_joint.round(6)} vs {w_pad.round(6)}", "differ by >0.9", np.abs(w_joint - w_pad).max() > 0.9)

# ---- T7.2 zero-padding semantics
N0, N1, d1, d2, k = 300, 200, 6, 4, 2
Xo = R.normal(size=(N0 + N1, d1)); Xn = np.tanh(R.normal(size=(N0 + N1, d1)) @ R.normal(size=(d1, d2)))
Y = R.normal(size=(N0 + N1, k)); Zf = np.hstack([Xo, Xn])
lam = 1.0
def ridge(Z, Y):
    return np.linalg.solve(lam * np.eye(Z.shape[1]) + Z.T @ Z, Z.T @ Y)
A = lam * np.eye(d1 + d2); B = np.zeros((d1 + d2, k))
A[:d1, :d1] += Xo[:N0].T @ Xo[:N0]; B[:d1] += Xo[:N0].T @ Y[:N0]          # old statistics, zero-padded
A += Zf[N0:].T @ Zf[N0:]; B += Zf[N0:].T @ Y[N0:]
w_pad = np.linalg.solve(A, B)
Zcf = Zf.copy(); Zcf[:N0, d1:] = 0.0                                       # counterfactual history
check("T7.2a", "zero-padded solution == joint ridge on counterfactual data (phi_new:=0 before t0)",
      float(np.abs(w_pad - ridge(Zcf, Y)).max()), "< 1e-12", np.abs(w_pad - ridge(Zcf, Y)).max() < 1e-12)
check("T7.2b", "...and != true joint ridge when phi_new is nonzero on history", float(np.abs(w_pad - ridge(Zf, Y)).max()), "> 1e-3",
      np.abs(w_pad - ridge(Zf, Y)).max() > 1e-3)
Zloc = Zf.copy(); Zloc[:N0, d1:] = 0.0          # new features that genuinely vanish on old inputs (local features)
A2 = lam * np.eye(d1 + d2); B2 = np.zeros((d1 + d2, k))
A2[:d1, :d1] += Zloc[:N0, :d1].T @ Zloc[:N0, :d1]; B2[:d1] += Zloc[:N0, :d1].T @ Y[:N0]
A2 += Zloc[N0:].T @ Zloc[N0:]; B2 += Zloc[N0:].T @ Y[N0:]
check("T7.2c", "phi_new == 0 on all pre-t0 inputs => zero-padding is exactly joint", float(np.abs(np.linalg.solve(A2, B2) - ridge(Zloc, Y)).max()),
      "< 1e-12", np.abs(np.linalg.solve(A2, B2) - ridge(Zloc, Y)).max() < 1e-12)

# ---- T7.4 backfill + block Cholesky
A11 = lam * np.eye(d1) + Xo.T @ Xo; B1 = Xo.T @ Y
L11 = cholesky(A11, lower=True)                                  # maintained before expansion
A21 = Xn.T @ Xo; A22 = lam * np.eye(d2) + Xn.T @ Xn; B2b = Xn.T @ Y   # backfilled from archive (one pass)
L21 = solve_triangular(L11, A21.T, lower=True).T                 # O(d2 d1^2)
L22 = cholesky(A22 - L21 @ L21.T, lower=True)                    # O(d1 d2^2 + d2^3)
L = np.block([[L11, np.zeros((d1, d2))], [L21, L22]])
w_bf = solve_triangular(L.T, solve_triangular(L, np.vstack([B1, B2b]), lower=True), lower=False)
check("T7.4", "archive backfill + block-Cholesky extension == joint ridge over all history",
      float(np.abs(w_bf - ridge(Zf, Y)).max()), "< 1e-12", np.abs(w_bf - ridge(Zf, Y)).max() < 1e-12)
for D1, D2 in [(1000, 100), (4000, 64)]:
    ext = D2 * D1 ** 2 + D1 * D2 ** 2 + D2 ** 3 / 3; full = (D1 + D2) ** 3 / 3
    info(f"flops (leading terms): extend chol d1={D1}, d2={D2}: {ext:.2e} vs refactor {full:.2e} (ratio {full/ext:.2f}); "
         f"backfill pass: N*(d2*d1 + d2^2 + d2*k) + N*cost(phi_new)")

# ---- T7.5 reservoir
Dr = 30
Psi = np.tanh(R.normal(size=(N0 + N1, 5)) @ R.normal(size=(5, Dr)))
S = Psi.T @ Psi; Sy = Psi.T @ Y                                    # tracked from t=0, O(Dr^2 + Dr k)
M = R.normal(size=(12, Dr))                                       # feature set chosen LATER (e.g. selected / combined)
w_res = np.linalg.solve(lam * np.eye(12) + M @ S @ M.T, M @ Sy)
check("T7.5", "reservoir: later feature set z = M psi gets exact joint statistics (no archive)",
      float(np.abs(w_res - ridge(Psi @ M.T, Y)).max()), "< 1e-10", np.abs(w_res - ridge(Psi @ M.T, Y)).max() < 1e-10)

# ---- T7.6 stagewise residual head
Af = lam * np.eye(d1 + d2) + Zf.T @ Zf; Bf = Zf.T @ Y; Wst = np.linalg.solve(Af, Bf)
c0 = (Y ** 2).sum()
J = lambda W: np.trace(W.T @ Af @ W) - 2 * np.trace(W.T @ Bf) + c0
W1o = np.linalg.solve(Af[:d1, :d1], Bf[:d1])                       # old head, frozen (fit on phi_old alone, all data)
W2s = np.linalg.solve(Af[d1:, d1:], Bf[d1:] - Af[d1:, :d1] @ W1o)  # residual head
Ws = np.vstack([W1o, W2s]); dlt = W1o - Wst[:d1]
S11 = Af[:d1, :d1] - Af[:d1, d1:] @ np.linalg.solve(Af[d1:, d1:], Af[d1:, :d1])
gap, pred = J(Ws) - J(Wst), np.trace(dlt.T @ S11 @ dlt)
check("T7.6a", "stagewise gap J(W_stage)-J(W_joint) == tr(d1^T S11 d1)", f"{gap:.6e} vs {pred:.6e}", "rel < 1e-8",
      abs(gap - pred) <= 1e-8 * abs(pred))
Q, _ = np.linalg.qr(Zf)                                            # orthogonalised features -> A12 = 0 (lam*I keeps it 0)
Zo = Q * np.sqrt(N0 + N1)
Ao = lam * np.eye(d1 + d2) + Zo.T @ Zo; Bo = Zo.T @ Y
W1 = np.linalg.solve(Ao[:d1, :d1], Bo[:d1]); W2 = np.linalg.solve(Ao[d1:, d1:], Bo[d1:] - Ao[d1:, :d1] @ W1)
check("T7.6b", "A12 = 0 (empirically orthogonal feature groups): stagewise == joint", float(np.abs(np.vstack([W1, W2]) - np.linalg.solve(Ao, Bo)).max()),
      "< 1e-12", np.abs(np.vstack([W1, W2]) - np.linalg.solve(Ao, Bo)).max() < 1e-12)

# ---- P7.7 subsampled archive
Nb = 20000
Xo2 = R.normal(size=(Nb, d1)); Xn2 = np.tanh(Xo2 @ R.normal(size=(d1, d2)) + 0.3 * R.normal(size=(Nb, d2)))
Y2 = np.hstack([Xo2, Xn2]) @ R.normal(size=(d1 + d2, k)) + 0.5 * R.normal(size=(Nb, k))
Zt = np.hstack([Xo2, Xn2]); Wtrue = ridge(Zt, Y2)
A11 = lam * np.eye(d1) + Xo2.T @ Xo2; B1 = Xo2.T @ Y2
errs = []
ms = [100, 400, 1600, 6400]
for m in ms:
    e = []
    for rep in range(30):
        idx = R.integers(0, Nb, size=m); sc = Nb / m
        A21 = sc * Xn2[idx].T @ Xo2[idx]; A22 = lam * np.eye(d2) + sc * Xn2[idx].T @ Xn2[idx]; B2 = sc * Xn2[idx].T @ Y2[idx]
        Ah = np.block([[A11, A21.T], [A21, A22]]); Bh = np.vstack([B1, B2])
        e.append(np.linalg.norm(np.linalg.solve(Ah, Bh) - Wtrue) / np.linalg.norm(Wtrue))
    errs.append(np.median(e))
slope = np.polyfit(np.log(ms), np.log(errs), 1)[0]
info(f"subsampled backfill rel err (median of 30) for m={ms}: {[f'{x:.2e}' for x in errs]}")
check("P7.7", "subsampled-archive backfill error ~ m^(-1/2)", float(slope), "slope in [-0.65,-0.35]", -0.65 <= slope <= -0.35)
finish()
