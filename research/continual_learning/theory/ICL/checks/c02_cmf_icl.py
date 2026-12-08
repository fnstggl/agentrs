"""C02 - Continual matrix factorisation (Peng, Giampouras & Vidal 2023, Sec. 3.2.2 and App. G) and rank-driven
expansion (ICL_EXTENSIONS Q4).

Checks:
  (a) K_t spans sum_{i<=t} S_i; reconstruction ||K K^T Y_i - Y_i|| = 0 for all i <= t (never forgets).
  (b) growth at step t == dim(S_t) - dim(S_t cap sum_{i<t} S_i) (Grassmann formula); recurrences add 0 columns.
  (c) order invariance of the final span; dual basis B_t (App. G) shrinks and annihilates every Y_i.
  (d) [THM-ours] growth tracks the intrinsic (linear) rank of the mechanism dictionary, not the number of
      experiences: 300 experiences drawn from 12 linear mechanisms -> 12 columns.
  (e) Counterexample (noise): exact-rank expansion grows to the ambient dimension; thresholded expansion with
      tau > noise level + leakage recovers 12 (Thm Q4.2 conditions).
  (f) Counterexample (nonlinearity): points on a circle (intrinsic dim 1) in a Fourier feature space -> growth =
      linear span dimension (2K), not 1.
  (g) Counterexample (drift): a 1-dim subspace drifting along a curve spanning R^20 -> growth 20.
"""
import sys
import numpy as np
from _common import report, summary, orth, subspace_dist, null_basis

rng = np.random.default_rng(7)


def cmf_step(K, Y, abs_tol, reorth=True):
    """Sec. 3.2.2 update K_t = [K_{t-1}, U_t], U_t = left singular vectors of (I - K K^T) Y above abs_tol.
    reorth=True uses a second projection pass (classical Gram-Schmidt twice) and re-orthogonalises U_t against K;
    reorth=False is the literal single-projection recipe."""
    R = Y - K @ (K.T @ Y)
    if reorth:
        R = R - K @ (K.T @ R)
    U, s, _ = np.linalg.svd(R, full_matrices=False)
    r = int((s > abs_tol).sum())
    Un = U[:, :r]
    if reorth and r:
        Un = Un - K @ (K.T @ Un)
        Un = np.linalg.qr(Un)[0]
    return np.hstack([K, Un]), r


def dual_step(B, Y, abs_tol):
    """App. G: B_t = B_{t-1} C_t, C_t = right singular vectors of Y^T B_{t-1} with zero singular values."""
    if B.shape[1] == 0:
        return B
    return B @ null_basis(Y.T @ B, abs_tol=abs_tol)


n, d = 50, 12
Mdict = np.linalg.qr(rng.standard_normal((n, d)))[0] @ np.diag(rng.uniform(0.5, 2.0, d))   # 12 mechanisms
tasks = []
for t in range(30):
    k = rng.integers(1, 5)
    idx = rng.choice(d, size=k, replace=False) if t < 20 else rng.choice(6, size=min(k, 3), replace=False)  # late tasks recur
    tasks.append(Mdict[:, idx] @ rng.standard_normal((len(idx), 6)))
tol = 1e-9
K, B = np.zeros((n, 0)), np.eye(n)
ok_rec, ok_growth, ok_dual = True, True, True
worst_rec = 0.0
for t, Y in enumerate(tasks):
    prev_dim = K.shape[1]
    K, r = cmf_step(K, Y, tol)
    B = dual_step(B, Y, tol)
    stack = np.hstack(tasks[: t + 1])
    true_dim = np.linalg.matrix_rank(stack, tol=1e-8)
    grass = true_dim - (np.linalg.matrix_rank(np.hstack(tasks[:t]), tol=1e-8) if t else 0)
    ok_growth &= (r == grass) and (K.shape[1] == true_dim)
    worst_rec = max(worst_rec, max(np.linalg.norm(K @ (K.T @ Yi) - Yi) / np.linalg.norm(Yi) for Yi in tasks[: t + 1]))
    ok_dual &= (B.shape[1] == n - K.shape[1]) and max(np.linalg.norm(Yi.T @ B) for Yi in tasks[: t + 1]) < 1e-9
growths = []
K2 = np.zeros((n, 0))
for Y in tasks:
    K2, r = cmf_step(K2, Y, tol)
    growths.append(r)
report("C02a reconstruction of every past task with K_t (max rel. error over t)", f"{worst_rec:.1e}", "<1e-10", worst_rec < 1e-10)
report("C02a final span == span(all data) (sin max principal angle)", f"{subspace_dist(K, orth(np.hstack(tasks))):.1e}", "<1e-10", subspace_dist(K, orth(np.hstack(tasks))) < 1e-10)
report("C02b growth per task == Grassmann increment; growth sequence", "".join(str(g) for g in growths), "matches rank increments; zeros on recurrences", ok_growth)
spans = []
for perm in range(5):
    order = rng.permutation(len(tasks))
    Kp = np.zeros((n, 0))
    for i in order:
        Kp, _ = cmf_step(Kp, tasks[i], tol)
    spans.append(subspace_dist(K, Kp))
report("C02c order invariance of the final span (5 random orders, max sin angle)", f"{max(spans):.1e}", "<1e-10", max(spans) < 1e-10)
report("C02c dual basis B_t: #cols = n - dim, annihilates all past Y_i", f"final {B.shape[1]} cols", f"{n - K.shape[1]}", ok_dual)

# (d) many experiences, few mechanisms
Kd = np.zeros((n, 0))
for e in range(300):
    idx = rng.choice(d, size=rng.integers(1, 4), replace=False)
    Kd, _ = cmf_step(Kd, Mdict[:, idx] @ rng.standard_normal((len(idx), 3)), tol)
report("C02d 300 experiences from 12 linear mechanisms: total columns", Kd.shape[1], "12 (intrinsic rank, not #experiences)", Kd.shape[1] == d)

# (e) noise
sigma, mcols = 1e-3, 3
tau_noise = 4 * sigma * (np.sqrt(n) + np.sqrt(mcols))       # > spectral norm of an n x m Gaussian noise block w.h.p.
tau_leak = 0.3                                              # noise level + (max ||Y0|| ~ 6) x (sin-angle error ~ 0.01..0.03)
stream = []
for e in range(300):
    idx = rng.choice(d, size=rng.integers(1, 4), replace=False)
    Y0 = Mdict[:, idx] @ rng.standard_normal((len(idx), mcols))
    stream.append((Y0, Y0 + sigma * rng.standard_normal((n, mcols))))
Ke, Kt1, Kt2 = np.zeros((n, 0)), np.zeros((n, 0)), np.zeros((n, 0))
growth_exact = []
for Y0, Y in stream:
    Ke, _ = cmf_step(Ke, Y, 1e-9 * np.linalg.norm(Y, 2))
    Kt1, _ = cmf_step(Kt1, Y, tau_noise)
    Kt2, _ = cmf_step(Kt2, Y, tau_leak)
    growth_exact.append(Ke.shape[1])
report("C02e noise sigma=1e-3: exact-rank expansion size after 10/50/300 experiences", f"{growth_exact[9]}/{growth_exact[49]}/{growth_exact[-1]}", "-> ambient n=50 (growth ~ #samples)", growth_exact[-1] == n)
maxY0 = max(np.linalg.norm(Y0, 2) for Y0, _ in stream)
report("C02e threshold = noise level only (tau=4 sigma(sqrt n+sqrt m)={:.3f}): size".format(tau_noise), Kt1.shape[1],
       ">12: spurious growth from leakage ||Y0||*sin(angle) of earlier noisy basis estimates", Kt1.shape[1] > d)
ang = subspace_dist(Kt2, orth(Mdict)) if Kt2.shape[1] == d else 1.0
report(f"C02e threshold with leakage margin (tau={tau_leak}, max||Y0||={maxY0:.1f}): size; sin angle to true span", f"{Kt2.shape[1]}; {ang:.1e}", "12; small", Kt2.shape[1] == d and ang < 5e-2)
# (f) nonlinear manifold
Kf = 25
thetas = rng.uniform(0, 2 * np.pi, 400)
Phi = np.vstack([np.cos(k * thetas) for k in range(1, Kf + 1)] + [np.sin(k * thetas) for k in range(1, Kf + 1)])
Kn = np.zeros((2 * Kf, 0))
for j in range(0, 400, 4):
    Kn, _ = cmf_step(Kn, Phi[:, j:j + 4], 1e-8)
report("C02f circle (intrinsic dim 1) in 50 Fourier features: expansion size", Kn.shape[1], "50 = linear span, not 1", Kn.shape[1] == 2 * Kf)
# literal single-pass projection (no re-orthogonalisation) on the same stream, where late residuals approach the tolerance
Kn1 = np.zeros((2 * Kf, 0))
for j in range(0, 400, 4):
    Kn1, _ = cmf_step(Kn1, Phi[:, j:j + 4], 1e-8, reorth=False)
orth_err = np.abs(Kn1.T @ Kn1 - np.eye(Kn1.shape[1])).max()
report("C02f' literal single-pass update on the same stream: #cols / max|K^TK-I|", f"{Kn1.shape[1]} / {orth_err:.1e}",
       ">50 cols (impossible for an orthonormal basis): loss of orthogonality; CGS2 version above gives 50", Kn1.shape[1] > 2 * Kf)

# (g) drift
nd = 20
Kg = np.zeros((nd, 0))
sizes = []
for t in np.linspace(0, 1, 200):
    v = np.cos(np.pi * np.arange(nd) * t)[:, None]
    Kg, _ = cmf_step(Kg, v, 1e-8)
    sizes.append(Kg.shape[1])
report("C02g drifting 1-dim subspace along a curve in R^20: expansion size after 200 steps", sizes[-1], "20 (=n): every task is 1-dim, the span is not", sizes[-1] == nd)
sys.exit(summary("c02_cmf_icl"))
