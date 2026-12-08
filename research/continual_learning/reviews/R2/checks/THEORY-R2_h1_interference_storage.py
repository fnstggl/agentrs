"""THEORY-R2 check on H1 (theory section T2(c), T4(iv); text as in proposals/H1/theory_draft.md, 13:10).

 (T4 iv) Saturation limit.  Exact Sherman-Morrison identity (T4):
            Delta_i = z_i^T A^-1 z_n / (1 + z_n^T A^-1 z_n) * e_n,     e_n = y_n - f(z_n).
         H1 states the lambda -> 0 limit at saturation as
            Delta_i -> z_i^T (Z^T Z)^+ z_n / (z_n^T (Z^T Z)^+ z_n) * e_n = O(1),
         i.e. without the "1 +" in the denominator.  The correct limit keeps it:
            Delta_i -> z_i^T (Z^T Z)^+ z_n / (1 + z_n^T (Z^T Z)^+ z_n) * e_n,
         which for N >> D is O(sqrt(D)/N) per stored key for isotropic features, not O(1).
 (T2 c)  H1 states "exactness needs Theta(min(N d, D^2)) state".  The proven counting bound is in BITS and for
         N << K is N log2(1 + (K-1)/N) ~ N log2 K, not N d.  A lower bound of min(N d, K) REALS for continuous state
         maps follows from invariance of domain IF the map (x_1..x_N) -> S = sum phi(x_i) phi(x_i)^T is an immersion
         at generic points (rank of its Jacobian = min(N d, K) up to the permutation symmetry, which does not
         reduce the dimension).  We measure that Jacobian rank for random Fourier features.

Run (from the research root):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src taskset -c 51 \
     /workspace/venvs/clr/bin/python reviews/R2/checks/THEORY-R2_h1_interference_storage.py
"""
import json
import os

import numpy as np

OUT = os.path.splitext(os.path.abspath(__file__))[0]
res = {}

# ---------------------------------------------------------------- T4 (iv)
rows = []
for D, N in ((50, 60), (50, 100), (50, 500), (50, 5000)):
    g = np.random.default_rng(D + N)
    Z = g.normal(size=(N, D)); y = g.normal(size=N)
    lam = 1e-10
    A = Z.T @ Z + lam * np.eye(D)
    Ainv = np.linalg.inv(A)
    W = Ainv @ (Z.T @ y)
    zn = g.normal(size=D); yn = g.normal()
    en = yn - zn @ W
    # exact change of predictions on stored keys after adding (zn, yn)
    A2 = A + np.outer(zn, zn)
    W2 = np.linalg.solve(A2, Z.T @ y + zn * yn)
    exact = Z @ (W2 - W)
    Pp = np.linalg.pinv(Z.T @ Z)
    q = zn @ Pp @ zn
    h1_formula = (Z @ Pp @ zn) / q * en
    corrected = (Z @ Pp @ zn) / (1 + q) * en
    rows.append({"D": D, "N": N, "z_n^T (Z^T Z)^+ z_n": float(q),
                 "max|exact Delta|": float(np.abs(exact).max()),
                 "max|H1 formula - exact|": float(np.abs(h1_formula - exact).max()),
                 "max|corrected - exact|": float(np.abs(corrected - exact).max()),
                 "ratio H1/exact (median)": float(np.median(np.abs(h1_formula) / np.abs(exact)))})
res["T4iv_saturation_limit"] = rows

# ---------------------------------------------------------------- T2 (c): Jacobian rank of (x_1..x_N) -> vech(S)
d, D = 3, 12
K = D * (D + 1) // 2
g = np.random.default_rng(0)
Om = g.normal(size=(D, d)); bb = g.uniform(0, 2 * np.pi, D)
iu = np.triu_indices(D)


def phi(x):
    return np.sqrt(2.0 / D) * np.cos(Om @ x + bb)


def dphi(x):                                   # D x d
    return -np.sqrt(2.0 / D) * np.sin(Om @ x + bb)[:, None] * Om


jr = []
for N in (2, 5, 10, 20, 26, 30, 40):
    X = g.normal(size=(N, d))
    J = np.zeros((K, N * d))
    for i in range(N):
        p, dp = phi(X[i]), dphi(X[i])
        for a in range(d):
            dS = np.outer(dp[:, a], p) + np.outer(p, dp[:, a])
            J[:, i * d + a] = dS[iu]
    sv = np.linalg.svd(J, compute_uv=False)
    rank = int((sv > 1e-10 * sv[0]).sum())
    jr.append({"N": N, "N*d": N * d, "K=D(D+1)/2": K, "jacobian_rank": rank, "min(Nd,K)": min(N * d, K)})
res["T2c_jacobian_rank_rff"] = {"d": d, "D": D, "rows": jr,
                                "counting_bound_bits_N<<K (N=5)": float(np.log2(1 + (K - 1) / 5) * 5)}

with open(OUT + ".json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
