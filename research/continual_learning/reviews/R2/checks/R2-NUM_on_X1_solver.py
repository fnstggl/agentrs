"""R2-NUM check on X1 G1 ("exact equality with joint ridge") and F6: solver tolerance, conditioning as the ledger
grows, silent non-convergence. Uses X1's own aen.py (read-only import) on the Exp1b stream (seed 0).

Run (from research root):
  taskset -c 48 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    /workspace/venvs/clr/bin/python reviews/R2/checks/R2-NUM_on_X1_solver.py

For each checkpoint t (tasks) and ridge lam:
  * kappa(A + lam I) = (lam_max(A) + lam) / lam_min(A + lam I)   (Lanczos for lam_max; lam_min checked)
  * X1's solve path: Jacobi-PCG, rtol 1e-12, maxiter 20000, x0 = 0 (cold, as in the restart check)
  * reference: mixed-precision iterative refinement (residual r = b - M x in 80-bit long double, correction by
    float64 PCG) until the correction is < 1e-18 relative -> accurate to ~float64 rounding of the true solution
  * forward error of X1's solve (weights, and predictions on 4,000 probe points), true residual, info flag
Also: float64 naive accumulation of b vs exactly rounded (fsum) after t tasks.
"""
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "X1", "proto"))
from aen import AEN, TilingFamily  # noqa: E402
from streams import stream_lowdim  # noqa: E402

t0 = time.time()
seed = 0
TMAX = int(os.environ.get("TMAX", "200"))
S = stream_lowdim(seed, n_tasks=TMAX)
tasks, d = S["tasks"], S["d"]
probe = np.concatenate([t["Xte"] for t in tasks[:100]])[:4000]
CHECK = [10, 100, TMAX]
LAMS = [1.0, 1e-2, 1e-4]
fam = TilingFamily("base", np.eye(d), np.zeros(d), np.ones(d), [0.5, 0.25, 0.125, 0.0625], 4, seed=seed * 101 + 1)
m = AEN([fam], lam=1.0)


def ld_matvec(M, x):
    """y = M x with products and sums in 80-bit long double."""
    data = M.data.astype(np.longdouble)
    prod = data * x.astype(np.longdouble)[M.indices]
    out = np.zeros(M.shape[0], dtype=np.longdouble)
    nz = np.diff(M.indptr) > 0
    out[nz] = np.add.reduceat(prod, M.indptr[:-1][nz])
    return out


def pcg(M, b, x0=None, rtol=1e-12, maxiter=20000):
    diag = M.diagonal()
    pre = spla.LinearOperator(M.shape, matvec=lambda v: v / diag)
    it = [0]
    def cb(_):
        it[0] += 1
    x, info = spla.cg(M, b, x0=np.zeros(M.shape[0]) if x0 is None else x0, rtol=rtol, atol=0.0, maxiter=maxiter,
                      M=pre, callback=cb)
    return x, int(info), it[0]


rows = []
for t, task in enumerate(tasks, start=1):
    m.observe(task["Xtr"], task["ytr"])
    if t not in CHECK:
        continue
    A = m.A.tocsr(); A.sort_indices(); b = m.b.copy(); D = A.shape[0]
    Phi_probe = m.features(probe, grow=False)
    # exact (correctly rounded) b for the accumulation-error measurement
    Xh = np.concatenate([tk["Xtr"] for tk in tasks[:t]]); yh = np.concatenate([tk["ytr"] for tk in tasks[:t]])
    Ph = m.features(Xh, grow=False).tocoo()
    contrib = Ph.data * yh[Ph.row]
    o = np.argsort(Ph.col, kind="stable"); cs, vs = Ph.col[o], contrib[o]
    bd = np.flatnonzero(np.diff(cs)) + 1
    b_exact = np.zeros(D)
    for sc, sv in zip(np.split(cs, bd), np.split(vs, bd)):
        b_exact[sc[0]] = math.fsum(sv.tolist())
    acc = {"b_naive_vs_fsum_max_rel": float(np.max(np.abs(b - b_exact) / np.maximum(np.abs(b_exact), 1e-300))),
           "b_naive_vs_fsum_n_bitwise_diff": int(np.sum(b != b_exact)),
           "A_is_integer_counts": bool(np.all(A.data == np.round(A.data)))}
    lam_max_A = float(spla.eigsh(A.astype(float), k=1, which="LA", return_eigenvectors=False, tol=1e-6)[0])
    for lam in LAMS:
        M = (A + lam * sp.identity(D, format="csr")).tocsr(); M.sort_indices()
        t1 = time.time()
        x, info, iters = pcg(M, b)
        t_solve = time.time() - t1
        r64 = float(np.linalg.norm(M @ x - b) / np.linalg.norm(b))
        # reference by iterative refinement with long-double residuals
        xr = x.copy(); hist = []
        for k in range(4):
            r = (b.astype(np.longdouble) - ld_matvec(M, xr))
            rel = float(np.sqrt(np.sum(r * r)) / np.sqrt(np.sum(b.astype(np.longdouble) ** 2)))
            hist.append(rel)
            dx, _, _ = pcg(M, r.astype(np.float64), rtol=1e-13, maxiter=8000)
            xr = (xr.astype(np.longdouble) + dx.astype(np.longdouble)).astype(np.float64)
            if np.linalg.norm(dx) <= 1e-18 * np.linalg.norm(xr):
                break
        r_ld = b.astype(np.longdouble) - ld_matvec(M, xr)
        ref_res = float(np.sqrt(np.sum(r_ld * r_ld)) / np.sqrt(np.sum(b.astype(np.longdouble) ** 2)))
        fe = float(np.linalg.norm(x - xr) / np.linalg.norm(xr))
        pe = Phi_probe @ x[: Phi_probe.shape[1]]; pr = Phi_probe @ xr[: Phi_probe.shape[1]]
        row = {"t": t, "n_samples": int(m.n), "D": int(D), "nnz_full": int(A.nnz), "lam": lam,
               "lam_max_A": lam_max_A, "kappa_bound": (lam_max_A + lam) / lam,
               "pcg_info": info, "pcg_iters": iters, "pcg_seconds": round(t_solve, 2),
               "true_rel_residual_f64": r64, "reference_rel_residual_ld": ref_res, "refine_hist": hist,
               "forward_rel_err_weights": fe,
               "pred_max_abs_err": float(np.max(np.abs(pe - pr))), "pred_scale": float(np.max(np.abs(pr))),
               "accumulation": acc}
        rows.append(row)
        print(json.dumps(row), flush=True)
        tmp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "R2-NUM_on_X1_solver.partial.json")
        json.dump(rows, open(tmp + ".tmp", "w"), indent=1); os.replace(tmp + ".tmp", tmp)

# lam_min(A + lam I) == lam check (A is singular: every tiling-level partitions unity -> collinear with bias)
v = np.zeros(m.n_feat)
v[0] = -1.0
for k, i in m.index.items():
    if len(k) > 1 and k[1] == 0 and k[2] == 0:  # all cells of level 0, tiling 0
        v[i] = 1.0
null_resid = float(np.linalg.norm(m.A @ v) / np.linalg.norm(v))
out = {"rows": rows, "null_vector_check_|A v|/|v|": null_resid,
       "note": "A v = 0 for v = (indicator of one tiling-level's cells) - bias, so lam_min(A + lam I) = lam exactly",
       "cpu_seconds": time.process_time(), "wall_seconds": time.time() - t0}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "R2-NUM_on_X1_solver.json"), "w") as f:
    json.dump(out, f, indent=1)
print("null", null_resid, "cpu", time.process_time())
