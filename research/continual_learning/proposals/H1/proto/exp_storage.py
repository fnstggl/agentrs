"""E1 + E8: the storage wall. Analytic persistent-byte formulas for every structure at D = 4,096 ... 262,144 and
measured cost (update time for 1,024 samples, solve time, peak RSS) where it fits the 16 GB per-process cap.
E8: growth of nnz(S) for k-of-D WTA features with the number of samples N (the wall returns for unstructured sparsity).

usage: python exp_storage.py <part>   part in {formulas, measure, nnz}
"""
from __future__ import annotations

import sys
import time

import common  # noqa: F401
import numpy as np

from common import peak_rss_gb, save_json
from hdam import DenseExact, RoutedBlockMemory, SparseWTAMemory

IN, M = 64, 10
GB = 1e9


def formulas():
    rows = []
    for D in (4096, 16384, 65536, 262144):
        b, g, ell, k = 256, 1024, 1024, 32
        rows.append({
            "D": D,
            "dense_full_GB": 8 * (D * D + D * M) / GB,
            "dense_packed_GB": 8 * (D * (D + 1) / 2 + D * M) / GB,
            "routed_b256_GB": 8 * (D * b + D * M) / GB,
            "routed_b256_packed_GB": 8 * (D * (b + 1) / 2 + D * M) / GB,
            "arrow_b256_g1024_GB": 8 * (D * (b + g + M) + g * g + g * M) / GB,
            "fd_ell1024_GB": 8 * (ell * D + D * M) / GB,
            "wta_k32_nnz_bound_N1e5_GB": 12 * min(D * D, 1e5 * k * k) / GB,
            "dual_N1e5_d64_GB": 8 * 1e5 * (IN + M) / GB,
            "dual_N1e7_d64_GB": 8 * 1e7 * (IN + M) / GB,
            "trainable_readout_params": D * M,
        })
    save_json("E1_storage_formulas.json", rows)
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def _time(L, n=1024, reps=2, seed=0):
    r = np.random.default_rng(seed)
    X = r.standard_normal((n * reps, IN)); Y = r.standard_normal((n * reps, M))
    t0 = time.time()
    for i in range(reps):
        L.observe(X[i * n:(i + 1) * n], Y[i * n:(i + 1) * n])
    t_up = (time.time() - t0) / reps
    t0 = time.time()
    p = L.predict(X[:256])
    t_solve = time.time() - t0
    return t_up, t_solve, bool(np.isfinite(p).all())


def _duplicate_running() -> bool:
    """True if another process is already running this exact script + arguments (queue/manual overlap guard)."""
    import os
    import sys
    me = os.getpid()
    want = [os.path.basename(sys.argv[0])] + sys.argv[1:]
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                args = f.read().decode(errors="ignore").split("\0")[:-1]
        except OSError:
            continue
        if len(args) >= len(want) + 1 and "python" in os.path.basename(args[0]) and \
                [os.path.basename(args[1])] + args[2:2 + len(want) - 1] == want:
            return True
    return False


def measure():
    if _duplicate_running():
        print("duplicate run in progress; exiting")
        return
    import json, os
    from common import RESULTS
    fp = os.path.join(RESULTS, "E1_storage_measured.json")
    if os.path.exists(fp) and len(json.load(open(fp))) >= 7:
        print("already complete; skipping")
        return
    rows = []
    cfgs = [("dense", 4096, lambda: DenseExact(IN, M, 4096, "relu", 1e-3, 0)),
            ("dense", 16384, lambda: DenseExact(IN, M, 16384, "relu", 1e-3, 0)),
            ("routed_b256", 65536, lambda: RoutedBlockMemory(IN, M, 8, 256, "relu", 1e-3, 0)),
            ("routed_b256", 262144, lambda: RoutedBlockMemory(IN, M, 10, 256, "relu", 1e-3, 0)),
            ("arrow_b256_g1024", 65536 + 1024, lambda: RoutedBlockMemory(IN, M, 8, 256, "relu", 1e-3, 0, global_dim=1024)),
            ("wta_k32_cg", 65536, lambda: SparseWTAMemory(IN, M, 65536, 32, 1e-1, 0, tol=1e-8, maxiter=500))]
    for name, D, mk in cfgs:
        t0 = time.time()
        L = mk()
        t_up, t_solve, ok = _time(L)
        res = L.resources()
        rec = {"structure": name, "D": D, "update_s_per_1024": t_up, "solve_plus_predict_s": t_solve, "finite": ok,
               "persistent_GB": res["persistent_bytes"] / GB, "peak_rss_GB_process": peak_rss_gb(),
               "active_flops_per_query": res.get("active_flops_per_query"), "total_s": time.time() - t0}
        if "cg_iters_last" in res:
            rec["cg_iters"] = res["cg_iters_last"]; rec["cg_cert_weight_err"] = L.certified_weight_error()
        print(rec, flush=True)
        rows.append(rec)
        del L
        save_json("E1_storage_measured.json", rows)
    rows.append({"structure": "dense", "D": 65536, "status": "not run: S alone = 34.4 GB float64 > 16 GB process cap"})
    save_json("E1_storage_measured.json", rows)


def nnz():
    import json, os
    from common import RESULTS
    p = os.path.join(RESULTS, "E8_wta_nnz.json")
    if os.path.exists(p) and len(json.load(open(p))) >= 12:      # already complete (queue duplicate)
        print("E8 already complete; skipping")
        return
    rows = []
    for D, k in ((16384, 16), (16384, 64), (65536, 32)):
        L = SparseWTAMemory(IN, 1, D, k, 1e-2, 0)
        r = np.random.default_rng(1)
        n = 0
        for N in (1000, 3000, 10000, 30000, 100000):
            if D * k * k * N > 65536 * 32 * 32 * 30000 * 1.01:
                break
            X = r.standard_normal((N - n, IN)); Y = r.standard_normal((N - n, 1))
            for s in range(0, len(X), 2000):
                L.observe(X[s:s + 2000], Y[s:s + 2000])
            n = N
            nz = L.S.nnz
            rec = {"D": D, "k": k, "N": N, "nnz": int(nz), "frac_of_dense": nz / D ** 2,
                   "N_k2_over_D2": N * k * k / D ** 2, "uniform_pred_frac": 1 - np.exp(-N * k * k / D ** 2),
                   "sparse_bytes_GB": 12 * nz / GB, "dense_bytes_GB": 8 * D * D / GB}
            print(rec, flush=True)
            rows.append(rec)
            save_json("E8_wta_nnz.json", rows)


def span():
    """T2 check: K = dim span{phi(x) phi(x)^T} (the number of reals an exact learner must keep, N -> inf) for small D.
    Dense random features -> D(D+1)/2; one-hot-block routed -> B b(b+1)/2; k-of-D WTA -> D(D+1)/2."""
    from hdam import FeatureMap, WTAFeatures, LSHRouter
    r = np.random.default_rng(0)
    rows = []
    D, b, B = 24, 6, 4
    X = r.standard_normal((4000, 8))
    fm = FeatureMap("relu", 8, D - 1, seed=0)
    Zd = fm(X)
    ro = LSHRouter(8, 2, 0); fl = FeatureMap("relu", 8, b - 1, seed=1)
    Zr = np.zeros((len(X), B * b)); rr = ro(X); Zl = fl(X)
    for i in range(len(X)):
        Zr[i, rr[i] * b:(rr[i] + 1) * b] = Zl[i]
    Zw = WTAFeatures(8, D, 3, 0, binary=True)(X).toarray()
    Zwr = WTAFeatures(8, D, 3, 0, binary=False)(X).toarray()
    iu = np.triu_indices(D)
    for name, Z in (("dense_relu", Zd), ("routed_B4_b6", Zr), ("wta_k3_binary", Zw), ("wta_k3_valued", Zwr)):
        V = np.einsum("ni,nj->nij", Z, Z)[:, iu[0], iu[1]]
        sv = np.linalg.svd(V, compute_uv=False)
        rank = int((sv > sv[0] * 1e-10).sum())
        rows.append({"features": name, "D": D, "dim_span_zzT": rank, "D(D+1)/2": D * (D + 1) // 2,
                     "B*b(b+1)/2": B * b * (b + 1) // 2})
        print(rows[-1], flush=True)
    save_json("E1_span_dim.json", rows)


if __name__ == "__main__":
    {"formulas": formulas, "measure": measure, "nnz": nnz, "span": span}[sys.argv[1]]()
