"""C09 - Plasticity renewal and exact expansion (ICL_EXTENSIONS Q3, Q10).

  (a) [THM-ours Q10.4] Exact unit recycling: in a layer with H units and N protected samples, a unit's outgoing
      contribution can be redistributed onto the other units inside the null space of the protected activations iff its
      protected activation column lies in the span of the others; then its incoming weights can be re-initialised with
      protected outputs EXACTLY unchanged. Number of simultaneously freeable units = H - rank(A(P)).
  (b) [THM-ours Q3.4] Compact-support expansion: a (2d+1)-ReLU bump gadget silent on every protected representation
      lets a new input take any target output exactly, while protected outputs are exactly unchanged.
  (c) [THM-ours Q3.2/Q3.3] Layer-local constrained least squares: targets for new samples are reachable iff they agree
      with the old map on every combination of new activations lying in the protected span; minimal-norm solution
      dW = R A_perp^+.
  (d) [THM-ours Q10.1] Under Assumption 1, saturation (K_t a single point) does not block a compatible new task; it does
      block a conflicting one.
"""
import sys
import numpy as np
from _common import report, summary, null_basis, pinv_abs

rng = np.random.default_rng(23)
relu = lambda z: np.maximum(z, 0)

# (a) exact recycling
din, H, N, dout = 10, 64, 20, 3
W = rng.standard_normal((H, din)) / np.sqrt(din); b = 0.1 * rng.standard_normal(H)
V = rng.standard_normal((dout, H)) / np.sqrt(H); c = rng.standard_normal(dout)
Xp = rng.standard_normal((N, din))
f = lambda W, b, V, X: relu(X @ W.T + b) @ V.T + c
y0 = f(W, b, V, Xp)
A = relu(Xp @ W.T + b)                      # N x H protected activations
rA = np.linalg.matrix_rank(A)
# choose a maximal set F of units whose columns are spanned by the rest: complement of a column basis
_, _, piv = __import__("scipy.linalg", fromlist=["qr"]).qr(A, pivoting=True)
basis = set(piv[:rA].tolist()); F = [k for k in range(H) if k not in basis]
V2 = V.copy()
for k in F:
    others = sorted(basis)
    coef = np.linalg.lstsq(A[:, others], A[:, k], rcond=None)[0]        # a_k = A_others coef
    V2[:, others] += np.outer(V2[:, k], coef)                          # move unit k's contribution onto the basis units
    V2[:, k] = 0.0
W2, b2 = W.copy(), b.copy()
W2[F] = rng.standard_normal((len(F), din)); b2[F] = rng.standard_normal(len(F))   # re-initialise freed units
err = np.abs(f(W2, b2, V2, Xp) - y0).max() / np.abs(y0).max()
report("C09a freeable units = H - rank(A(P)); protected rel. change after freeing + re-initialising them", f"{len(F)} = {H} - {rA}; {err:.1e}", "<1e-12", len(F) == H - rA and err < 1e-12)

# (b) compact-support gadget
d = 5
Xp = rng.standard_normal((30, d)); x_new = rng.standard_normal(d)
g = x_new
rho = 0.9 * np.min(np.abs(Xp - g).sum(1))   # l1 radius below the nearest protected point


def bump(X):
    l1 = relu(X - g).sum(1) + relu(g - X).sum(1)          # 2d ReLUs compute ||x - g||_1
    return relu(1 - l1 / rho)                             # 1 more ReLU


base = lambda X: np.sin(X).sum(1)                         # any frozen old function
target = 7.0
cgad = target - base(x_new[None])[0]
fn = lambda X: base(X) + cgad * bump(X)
near = x_new + 0.2 * rho / d * rng.standard_normal(d)
report("C09b bump gadget: protected max |change| / new-input output / output change at a nearby non-protected input",
       f"{np.abs(fn(Xp) - base(Xp)).max():.1e} / {fn(x_new[None])[0]:.3f} / {abs(fn(near[None])[0] - base(near[None])[0]):.2f}",
       "0 / 7.000 / >0 (local, non-generalising learning)", np.abs(fn(Xp) - base(Xp)).max() == 0.0 and abs(fn(x_new[None])[0] - target) < 1e-12)

# (c) layer-local constrained least squares
dl, Np, Nn, do = 8, 5, 4, 3
Aold = rng.standard_normal((dl, Np)); Wl = rng.standard_normal((do, dl))
S = np.linalg.qr(Aold)[0]
Anew = rng.standard_normal((dl, Nn)); Anew[:, 0] = Aold @ rng.standard_normal(Np)    # new sample 0 lies in the protected span
Aperp = Anew - S @ (S.T @ Anew)
T_ok = Wl @ Anew + rng.standard_normal((do, Nn)); T_ok[:, 0] = Wl @ Anew[:, 0]    # consistent with old map on sample 0
T_bad = T_ok.copy(); T_bad[:, 0] += 1.0
for name, T in (("consistent targets", T_ok), ("target changes the in-span sample", T_bad)):
    R = T - Wl @ Anew
    dW = R @ np.linalg.pinv(Aperp, rcond=1e-10)
    dW = dW - (dW @ S) @ S.T                                                   # stay in the protected null space
    res = np.abs((Wl + dW) @ Anew - T).max(); prot = np.abs(dW @ Aold).max()
    ok = (res < 1e-10) if name == "consistent targets" else (res > 0.5)
    report(f"C09c layer-local constrained LS, {name}: residual on new targets / change on protected inputs", f"{res:.1e} / {prot:.1e}",
           "~0 / ~0" if name == "consistent targets" else ">0 (unreachable) / ~0", ok and prot < 1e-10)

# (d) saturation vs compatibility
n = 6
ws = rng.standard_normal(n)
Xs = [rng.standard_normal((3, n)) for _ in range(2)]
w, K = np.zeros(n), np.eye(n)
for X in Xs:
    tol = 1e-10 * max(X.shape) * np.linalg.norm(X, 2)
    Xb = X @ K; w = w + K @ (pinv_abs(Xb, tol) @ (X @ ws - X @ w)); K = K @ null_basis(Xb, abs_tol=tol)
Xn = rng.standard_normal((4, n))
report("C09d after saturation (dim K = 0): loss on a new compatible task / on a conflicting task",
       f"dimK={K.shape[1]}; {np.sum((Xn @ w - Xn @ ws) ** 2):.1e} / {np.sum((Xn @ w - Xn @ (ws + 0.5)) ** 2):.2f}",
       "0 / >0 (saturation only bites when Assumption 1 fails)", K.shape[1] == 0 and np.sum((Xn @ w - Xn @ ws) ** 2) < 1e-18 and np.sum((Xn @ w - Xn @ (ws + 0.5)) ** 2) > 1e-2)
sys.exit(summary("c09_plasticity_expansion"))
