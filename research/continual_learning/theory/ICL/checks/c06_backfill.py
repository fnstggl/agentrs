"""C06 - Representation change vs stored statistics (ICL_EXTENSIONS Q5, Q6; directive Sec. 9).

  (a) [THM-ours Q5.2] Two datasets with IDENTICAL old-feature sufficient statistics (A = sum phi phi^T, B = sum phi y,
      sum y^2) but different statistics for a new feature -> the joint solution with the new feature cannot be a
      function of the stored statistics.
  (b) [THM-ours Q5.3] Zero-padding the old statistics for new features equals joint ridge iff the new features are
      zero (silent) on all old data; error otherwise.
  (c) [THM-ours Q5.4] Known invertible linear re-parametrisation phi' = M phi: migrating (A, B) -> (M A M^T, M B) gives
      the joint least-squares solution in the new coordinates exactly and leaves predictions unchanged (lambda = 0);
      with ridge lambda > 0 and non-orthogonal M, migration is exact for the *new* objective but predictions change
      (the regulariser is not invariant).
"""
import sys
import numpy as np
from _common import report, summary

rng = np.random.default_rng(13)

# (a)
s2 = np.sqrt(2.0)
D1 = (np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([1.0, 1.0]))
D2 = (np.array([[1 / s2, 1 / s2], [1 / s2, -1 / s2]]), np.array([s2, 0.0]))
stats_ = lambda D: (D[0].T @ D[0], D[0].T @ D[1], D[1] @ D[1])
A1, B1, c1 = stats_(D1); A2, B2, c2 = stats_(D2)
same = np.allclose(A1, A2) and np.allclose(B1, B2) and np.isclose(c1, c2)
newf = lambda X: (X[:, 0] * X[:, 1])[:, None]
Xnew = np.array([[1.0, 1.0], [2.0, -1.0], [0.5, 0.3]]); ynew = np.array([2.0, 0.0, 1.0])


def joint(D):
    Phi = np.vstack([np.hstack([D[0], newf(D[0])]), np.hstack([Xnew, newf(Xnew)])])
    y = np.concatenate([D[1], ynew])
    return np.linalg.solve(Phi.T @ Phi + 1e-3 * np.eye(3), Phi.T @ y)


j1, j2 = joint(D1), joint(D2)
report("C06a identical old statistics (A,B,y^Ty) for D1={e1,e2} and D2={rotated}", same, "True", same)
report("C06a ...but joint ridge solutions with new feature x1*x2 differ by", f"{np.linalg.norm(j1 - j2):.3f}", ">0 => backfill needs the raw data", np.linalg.norm(j1 - j2) > 1e-2)

# (b) zero padding
n, mo, mn, lam = 5, 200, 50, 1e-2
Xo, Xn = rng.standard_normal((mo, n)), rng.standard_normal((mn, n)) + 1.5
wt = rng.standard_normal(n)
u = rng.standard_normal(n)
feats = {"ReLU feature (active on old data)": lambda X: np.maximum(X @ u - 0.5, 0)[:, None],
         "compact-support feature silent on old data": lambda X: np.maximum(1 - np.linalg.norm(X - 1.5, axis=1) / 1.2, 0)[:, None]}
for name, g in feats.items():
    go, gn = g(Xo), g(Xn)
    yo = Xo @ wt + 0.1 * rng.standard_normal(mo)
    yn = Xn @ wt + 2.0 * gn[:, 0] + 0.1 * rng.standard_normal(mn)
    Ao, Bo = Xo.T @ Xo, Xo.T @ yo
    Apad = np.zeros((n + 1, n + 1)); Apad[:n, :n] = Ao
    Bpad = np.concatenate([Bo, [0.0]])
    Fn = np.hstack([Xn, gn])
    w_pad = np.linalg.solve(Apad + Fn.T @ Fn + lam * np.eye(n + 1), Bpad + Fn.T @ yn)
    Fall = np.vstack([np.hstack([Xo, go]), Fn])
    w_joint = np.linalg.solve(Fall.T @ Fall + lam * np.eye(n + 1), Fall.T @ np.concatenate([yo, yn]))
    frac = float(np.mean(go[:, 0] != 0))
    gap = np.linalg.norm(w_pad - w_joint) / np.linalg.norm(w_joint)
    silent = frac == 0.0
    report(f"C06b zero-padded RLS vs joint ridge, {name} (fraction of old samples where feature != 0: {frac:.2f})", f"rel. gap {gap:.1e}",
           "<1e-12" if silent else ">1e-3", (gap < 1e-12) if silent else (gap > 1e-3))

# (c) linear migration
Mm = rng.standard_normal((n, n)) + 2 * np.eye(n)
Xo = rng.standard_normal((mo, n)); yo = Xo @ wt + 0.1 * rng.standard_normal(mo)
Ao, Bo = Xo.T @ Xo, Xo.T @ yo
w_old = np.linalg.solve(Ao, Bo)
Am, Bm = Mm @ Ao @ Mm.T, Mm @ Bo
w_mig = np.linalg.solve(Am, Bm)
Xp = Xo @ Mm.T
w_raw = np.linalg.lstsq(Xp, yo, rcond=None)[0]
Xt = rng.standard_normal((20, n))
pred_gap = np.abs(Xt @ Mm.T @ w_mig - Xt @ w_old).max()
report("C06c lambda=0: migrated statistics == joint LS on re-featurised raw data; prediction change on fresh inputs",
       f"{np.linalg.norm(w_mig - w_raw) / np.linalg.norm(w_raw):.1e}; {pred_gap:.1e}", "<1e-10; <1e-10", np.linalg.norm(w_mig - w_raw) / np.linalg.norm(w_raw) < 1e-10 and pred_gap < 1e-10)
lam = 5.0
w_old_r = np.linalg.solve(Ao + lam * np.eye(n), Bo)
w_mig_r = np.linalg.solve(Am + lam * np.eye(n), Bm)
w_raw_r = np.linalg.solve(Xp.T @ Xp + lam * np.eye(n), Xp.T @ yo)
report("C06c ridge lambda=5, non-orthogonal M: migrated == joint ridge in new coordinates; but predictions change by",
       f"{np.linalg.norm(w_mig_r - w_raw_r) / np.linalg.norm(w_raw_r):.1e}; {np.abs(Xt @ Mm.T @ w_mig_r - Xt @ w_old_r).max():.1e}",
       "<1e-10; >0 (regulariser not invariant)", np.linalg.norm(w_mig_r - w_raw_r) / np.linalg.norm(w_raw_r) < 1e-10 and np.abs(Xt @ Mm.T @ w_mig_r - Xt @ w_old_r).max() > 1e-6)
sys.exit(summary("c06_backfill"))
