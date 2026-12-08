"""E2: capacity and saturation on independent random facts (key x ~ N(0, I_d), value y ~ N(0, 1)).

For each memory we stream facts in chunks and, at checkpoints N = rho * D, measure the per-fact squared retrieval error
e_i = (yhat_i - y_i)^2 / Var(y) over ALL facts stored so far. Predictions to falsify (PROPOSAL.md T3, T3b):
  dense exact, lam -> 0: mean e = (1 - D/N)_+ (global, uniform degradation past D);
  routed blocks: mean e = sum_j E(n_j - b)_+ / N with n_j ~ Binomial(N, 1/B) (local degradation);
  every variant: N_eps <= D (rank bound), independent of sparsity k.
usage: python exp_capacity.py <group> [seeds]
"""
from __future__ import annotations

import sys
import time

import common  # noqa: F401
import numpy as np
from scipy import stats

from common import peak_rss_gb, save_json
from hdam import DenseExact, DiagRidge, DiagWTA, FDSketchRidge, RoutedBlockMemory, SparseWTAMemory

RHOS = [0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0]
EPS = [1e-4, 1e-2, 1e-1]


def balls_bins_pred(N, B, b):
    """E[sum_j (n_j - b)_+] / N for n_j ~ Bin(N, 1/B): mean error of exact least squares in overflowing blocks."""
    k = np.arange(b + 1, N + 1)
    pm = stats.binom.pmf(k, N, 1.0 / B)
    return float(B * np.sum((k - b) * pm) / N)


def run(make, D, in_dim, seed, Bb=None, chunk=None):
    r = np.random.default_rng(10_000 + seed)
    Nmax = int(max(RHOS) * D)
    X = r.standard_normal((Nmax, in_dim))
    Y = r.standard_normal((Nmax, 1))
    L = make()
    chunk = chunk or max(64, D // 16)
    stored = 0
    out = []
    t0 = time.time()
    for rho in RHOS:
        N = int(rho * D)
        while stored < N:
            e = min(N, stored + chunk)
            L.observe(X[stored:e], Y[stored:e])
            stored = e
        p = L.predict(X[:N])
        err = ((p - Y[:N]) ** 2).ravel()
        rec = {"rho": rho, "N": N, "mean_err": float(err.mean()), "max_err": float(err.max()),
               "q50": float(np.quantile(err, 0.5)), "q99": float(np.quantile(err, 0.99)),
               "frac_le": {str(e_): float((err <= e_).mean()) for e_ in EPS},
               "first_task_mean_err": float(err[:chunk].mean()),
               "pred_dense_ls": max(0.0, 1.0 - D / N), "t": time.time() - t0}
        if Bb is not None:
            rec["pred_balls_bins"] = balls_bins_pred(N, *Bb)
        if hasattr(L, "certified_weight_error"):
            rec["cg_cert"] = L.certified_weight_error()
            rec["cg_iters"] = L.last_iters
        out.append(rec)
        print(f"  {L.name} N={N} mean={rec['mean_err']:.3e} max={rec['max_err']:.2e} "
              f"f<=1e-2={rec['frac_le']['0.01']:.3f} pred={rec['pred_dense_ls']:.3f} "
              f"{'bb=%.3f' % rec['pred_balls_bins'] if Bb else ''} t={rec['t']:.0f}s", flush=True)
    return {"learner": L.name, "D": D, "in_dim": in_dim, "seed": seed, "curve": out, "resources": L.resources(),
            "peak_rss_gb": peak_rss_gb()}


def configs(group, in_dim):
    m = 1
    C = []
    if group == "dense":
        for D in (256, 1024, 4096):
            for lam in (1e-6, 1e-3, 1e-1):
                C.append((f"dense-relu-D{D}-lam{lam:g}", D, None,
                          lambda s, D=D, lam=lam: DenseExact(in_dim, m, D, "relu", lam, s)))
    elif group == "routed":
        for D in (1024, 4096, 16384, 65536):
            for b in (64, 256):
                if D // b < 2:
                    continue
                bits = int(np.log2(D // b))
                C.append((f"routed-D{D}-b{b}", D, (D // b, b),
                          lambda s, bits=bits, b=b: RoutedBlockMemory(in_dim, m, bits, b, "relu", 1e-6, s)))
    elif group == "arrow":
        for D, b, g in ((4096, 64, 256), (16384, 256, 512)):
            bits = int(np.log2((D - g) // b)) if False else int(np.log2(D // b))
            C.append((f"arrow-D{D}+g{g}-b{b}", D + g, (D // b, b),
                      lambda s, bits=bits, b=b, g=g: RoutedBlockMemory(in_dim, m, bits, b, "relu", 1e-6, s,
                                                                       global_dim=g)))
    elif group == "wta":
        for D, ks in ((1024, (8, 32, 128)), (4096, (8, 32))):
            for k in ks:
                C.append((f"wta-D{D}-k{k}", D, None,
                          lambda s, D=D, k=k: SparseWTAMemory(in_dim, m, D, k, 1e-6, s, exact=True)))
    elif group == "approx":
        for D in (1024, 4096):
            C.append((f"diag-D{D}", D, None, lambda s, D=D: DiagRidge(in_dim, m, D, "relu", 1e-6, s)))
            C.append((f"diagwta-D{D}-k32", D, None, lambda s, D=D: DiagWTA(in_dim, m, D, 32, 1e-9, s)))
            for ell in (D // 8, D // 2):
                C.append((f"fd-D{D}-ell{ell}", D, None,
                          lambda s, D=D, ell=ell: FDSketchRidge(in_dim, m, D, ell, "relu", 1e-6, s)))
    return C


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


def main():
    if _duplicate_running():
        print("duplicate run in progress; exiting")
        return
    group = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2]
    in_dim = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    import json, os
    from common import RESULTS
    fp = os.path.join(RESULTS, f"E2_capacity_{group}_d{in_dim}.json")
    if os.path.exists(fp) and len(json.load(open(fp))) >= len(configs(group, in_dim)) * len(seeds):
        print("already complete; skipping")
        return
    res = []
    for name, D, Bb, mk in configs(group, in_dim):
        for s in seeds:
            print(name, "seed", s, flush=True)
            r = run(lambda: mk(s), D, in_dim, s, Bb)
            r["config"] = name
            res.append(r)
            save_json(f"E2_capacity_{group}_d{in_dim}.json", res)


if __name__ == "__main__":
    main()
