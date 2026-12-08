"""R2-NUM checks on H1 T1/T2/T6: accuracy of the "exact" variants in floating point, the CG certificate, and the
co-activation span K that sets the storage wall. Uses H1's own hdam.py (read-only import).

Run (from research root):
  PYTHONPATH=src taskset -c 48 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    /workspace/venvs/clr/bin/python reviews/R2/checks/R2-NUM_on_H1_solvers.py

 a  dual (raw data, Gram Cholesky) vs primal (S Cholesky) forms of HybridExact past N > D, lam from 1e-2 to 1e-8,
    against a reference from long-double iterative refinement of the same ridge problem (same float64 features).
    T1 says the forms are identical in exact arithmetic; the dual's alpha carries components of Y in null(K)
    amplified by 1/lam that must cancel in W = Z^T alpha.
 b  SparseWTAMemory (block PCG) certificate ||W - W*||_F <= ||R||_F / lam: computed float64 residual vs long-double
    residual vs actual error, tol 1e-10 / 1e-12, lam 1e-2 .. 1e-6; does maxiter stop silently?
 c  co-activation span K = dim span{z z^T : x in X} for DENSE random features at low input dimension d: T2's wall
    "K = D(D+1)/2 for dense random features" was measured at d = 64 only. Exact-arithmetic rank and eps-ranks, and a
    compressed exact state for the d = 1 relu case.
"""
import json
import os
import sys
import time

import numpy as np
from scipy import linalg as sla

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "H1", "proto"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from hdam import HybridExact, SparseWTAMemory  # noqa: E402
from clr.analytic import FeatureMap  # noqa: E402

t0 = time.time()
OUT = {}
LD = np.longdouble


def refine_primal(Z, Y, lam, iters=8):
    """reference ridge solution for float64 data (Z, Y): S and B in long double, corrections by float64 Cholesky."""
    Zl = Z.astype(LD); Yl = Y.astype(LD)
    S = Zl.T @ Zl; Bm = Zl.T @ Yl
    A = S + LD(lam) * np.eye(Z.shape[1], dtype=LD)
    fac = sla.cho_factor(A.astype(np.float64), lower=True)
    W = sla.cho_solve(fac, Bm.astype(np.float64)).astype(LD)
    hist = []
    for _ in range(iters):
        R = Bm - A @ W
        hist.append(float(np.sqrt((R.astype(np.float64) ** 2).sum()) / np.sqrt((Bm.astype(np.float64) ** 2).sum())))
        W = W + sla.cho_solve(fac, R.astype(np.float64)).astype(LD)
    return W, hist


# ---------------------------------------------------------------- a  dual vs primal
rng = np.random.default_rng(3)
D, d, m = 256, 16, 1
rows = []
for N in [128, 1024, 4096]:
    X = rng.standard_normal((N, d)); Y = np.sin(X[:, :1]) + 0.1 * rng.standard_normal((N, 1))
    Xt = rng.standard_normal((500, d))
    for lam in [1e-2, 1e-4, 1e-6, 1e-8]:
        rec = {"N": N, "D": D, "lam": lam}
        try:
            Ld = HybridExact(d, m, D, "rff", lam, 0, force="dual")
            for s in range(0, N, 256):
                Ld.observe(X[s:s + 256], Y[s:s + 256])
            Lp = HybridExact(d, m, D, "rff", lam, 0, force="primal")
            for s in range(0, N, 256):
                Lp.observe(X[s:s + 256], Y[s:s + 256])
            Z = Lp.phi(X); Zt = Lp.phi(Xt)
            Wr, hist = refine_primal(Z, Y, lam)
            pr = (Zt.astype(LD) @ Wr).astype(np.float64)[:, 0]
            prt = (Z.astype(LD) @ Wr).astype(np.float64)[:, 0]
            pdual, pprim = Ld.predict(Xt)[:, 0], Lp.predict(Xt)[:, 0]
            scale = float(np.max(np.abs(pr)))
            rec.update({"ref_refine_hist": hist[-3:],
                        "dual_pred_max_abs_err": float(np.max(np.abs(pdual - pr))),
                        "primal_pred_max_abs_err": float(np.max(np.abs(pprim - pr))),
                        "dual_train_pred_max_abs_err": float(np.max(np.abs(Ld.predict(X)[:, 0] - prt))),
                        "primal_train_pred_max_abs_err": float(np.max(np.abs(Lp.predict(X)[:, 0] - prt))),
                        "dual_W_rel_err": float(np.linalg.norm(Ld.W - Wr.astype(np.float64)) / np.linalg.norm(Wr.astype(np.float64))),
                        "primal_W_rel_err": float(np.linalg.norm(Lp.W - Wr.astype(np.float64)) / np.linalg.norm(Wr.astype(np.float64))),
                        "pred_scale": scale})
        except Exception as e:  # e.g. Cholesky failure in the dual append
            rec["error"] = repr(e)[:200]
        rows.append(rec)
        print("a", json.dumps(rec), flush=True)
OUT["a_dual_vs_primal"] = rows

# ---------------------------------------------------------------- b  CG certificate
rows = []
d = 16
X = rng.standard_normal((3000, d)); Y = np.tanh(X[:, :2].sum(1, keepdims=True)) + 0.05 * rng.standard_normal((3000, 1))
for lam in [1e-2, 1e-4, 1e-6]:
    for tol in [1e-10, 1e-12]:
        Lw = SparseWTAMemory(d, 1, 512, 16, lam, 0, tol=tol, maxiter=5000)
        Lw.observe(X, Y)
        Lw._solve()
        A = Lw.S.toarray() + lam * np.eye(512)
        # reference: long-double refinement on the same S, B
        Al = A.astype(LD); Bl = Lw.B.astype(LD)
        fac = sla.cho_factor(A, lower=True)
        Wr = sla.cho_solve(fac, Lw.B).astype(LD)
        for _ in range(8):
            Wr = Wr + sla.cho_solve(fac, (Bl - Al @ Wr).astype(np.float64)).astype(LD)
        Rld = Bl - Al @ Lw.W.astype(LD)
        err = float(np.linalg.norm((Lw.W.astype(LD) - Wr).astype(np.float64)))
        ev = np.linalg.eigvalsh(A)
        rec = {"lam": lam, "tol": tol, "iters": int(Lw.last_iters), "hit_maxiter": bool(Lw.last_iters >= 5000),
               "kappa_A": float(ev[-1] / ev[0]), "lam_min_A": float(ev[0]),
               "certificate_float64_R_over_lam": float(Lw.certified_weight_error()),
               "certificate_longdouble_R_over_lam": float(np.sqrt((Rld.astype(np.float64) ** 2).sum()) / lam),
               "certificate_float64_R_over_lam_min": float(Lw.last_resid / ev[0]),
               "actual_W_err_F": err,
               "certificate_holds": bool(err <= Lw.certified_weight_error()),
               "rel_W_err": err / float(np.linalg.norm(Wr.astype(np.float64)))}
        rows.append(rec)
        print("b", json.dumps(rec), flush=True)
OUT["b_cg_certificate"] = rows

# ---------------------------------------------------------------- c  span K for dense features at low input dimension
rows = []
Dk = 40
iu = np.triu_indices(Dk)
for kind in ["relu", "rff"]:
    for d in [1, 2, 4, 8, 64]:
        fm = FeatureMap(kind, d, Dk - 1, seed=1, scale=1.0, bias=True)
        Xs = np.random.default_rng(9).standard_normal((6000, d))
        Z = fm(Xs)
        Pm = (Z[:, :, None] * Z[:, None, :])[:, iu[0], iu[1]]  # (n, K_full)
        sv = np.linalg.svd(Pm, compute_uv=False); sv = sv / sv[0]
        rec = {"kind": kind, "d": d, "D": Dk, "K_full": int(len(iu[0])),
               "rank_rel_1e-12": int(np.sum(sv > 1e-12)), "rank_rel_1e-8": int(np.sum(sv > 1e-8)),
               "rank_rel_1e-4": int(np.sum(sv > 1e-4))}
        rows.append(rec)
        print("c", json.dumps(rec), flush=True)
OUT["c_span_K_dense_low_d"] = rows

# compressed exact state for relu d = 1: store coordinates of S in a basis of V (K numbers) instead of D(D+1)/2
fm = FeatureMap("relu", 1, Dk - 1, seed=1, scale=1.0, bias=True)
Xs = np.random.default_rng(9).standard_normal((6000, 1)); Zs = fm(Xs)
Pm = (Zs[:, :, None] * Zs[:, None, :])[:, iu[0], iu[1]]
U, sv, Vt = np.linalg.svd(Pm, full_matrices=False)
K = int(np.sum(sv / sv[0] > 1e-12))
Vb = Vt[:K]  # orthonormal basis of the (numerical) span, as packed upper-triangular vectors
Xh = np.random.default_rng(10).standard_normal((5000, 1)) * 1.3; Yh = np.sin(2 * Xh) + 0.1 * np.random.default_rng(11).standard_normal((5000, 1))
Zh = fm(Xh)
S = Zh.T @ Zh; Bv = Zh.T @ Yh
s_pack = S[iu]
coords = Vb @ s_pack                      # the K-number state
s_rec = Vb.T @ coords
S_rec = np.zeros((Dk, Dk)); S_rec[iu] = s_rec; S_rec = S_rec + S_rec.T - np.diag(np.diag(S_rec))
lam = 1e-3
W_full = np.linalg.solve(S + lam * np.eye(Dk), Bv); W_rec = np.linalg.solve(S_rec + lam * np.eye(Dk), Bv)
Xq = np.linspace(-3, 3, 400)[:, None]
OUT["c_compressed_state_relu_d1"] = {"D": Dk, "K_full": int(len(iu[0])), "K_numerical": K,
                                     "state_numbers_full": int(len(iu[0]) + Dk + 1), "state_numbers_compressed": int(K + Dk + 1),
                                     "S_reconstruction_max_rel": float(np.max(np.abs(S_rec - S)) / np.max(np.abs(S))),
                                     "pred_max_abs_diff": float(np.max(np.abs(fm(Xq) @ (W_full - W_rec)))),
                                     "pred_scale": float(np.max(np.abs(fm(Xq) @ W_full))),
                                     "note": "history drawn from a different input distribution than the basis sample"}
print("c2", json.dumps(OUT["c_compressed_state_relu_d1"]), flush=True)

OUT["cpu_seconds"] = time.process_time(); OUT["wall_seconds"] = time.time() - t0
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "R2-NUM_on_H1_solvers.json"), "w") as f:
    json.dump(OUT, f, indent=1)
