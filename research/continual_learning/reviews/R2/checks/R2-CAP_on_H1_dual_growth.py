"""R2-CAP check on H1: growth of the dual (raw-data) form of HybridExact -- persistent vs active memory, per-update
compute and restart cost as functions of history N.

H1 (T2(c), §8.2, E1/E4): HybridExact stores raw (X, Y) "while N(d+m) < D(D+1)/2 + Dm, then primal" and is
"storage-optimal up to logs"; "the dual (raw data) form runs D = 65,536 and 262,144 while N is small"; E4 reports
persistent bytes = raw data only (921,600 B for the comp stream at every D).  In the code (hdam.py HybridExact) the
dual form also keeps two NON-persistent caches: the Cholesky factor of the N x N Gram (+ lam I) and an N x D float64
feature cache (amortised doubling), and a reload replays the whole incremental Gram build.

This script runs H1's HybridExact (read-only import; force="dual"; rff; lam = 0.01; in_dim 16, m = 2 as the comp
stream; batches of 64 = one comp task) at D = 4096, and records per checkpoint: N, persistent bytes (H1 accounting),
cache bytes (Cholesky + feature cache), process RSS, CPU of the last observe + W recompute, and the CPU of a
reload (load_state_dict replay).  Then fits the growth exponents and extrapolates to D = 65,536 and N = 64k / 640k
(= 1,000 / 10,000 comp tasks), and computes the N at which the dual form switches to primal under H1's rule.
Run: taskset -c 49, 1 thread, ~4-6 CPU-min.
"""
import json
import os
import resource
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "proposals/H1/proto"))
import numpy as np  # noqa: E402
from hdam import HybridExact  # noqa: E402

D, IN, M, LAM, BATCH = 4096, 16, 2, 1e-2, 64
CKPTS = [1024, 2048, 4096, 6144, 8192]


def rss_gb():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9


def main():
    t0 = time.time()
    r = np.random.default_rng(0)
    L = HybridExact(IN, M, D, "rff", LAM, 0, 1.0, False, force="dual")
    rows, n = [], 0
    while n < CKPTS[-1]:
        x = r.standard_normal((BATCH, IN)); y = r.standard_normal((BATCH, M))
        c0 = time.process_time()
        L.observe(x, y)
        c1 = time.process_time()
        _ = L.predict(x[:1])             # forces the W recompute (alpha solve + Z^T alpha)
        c2 = time.process_time()
        n += BATCH
        if n in CKPTS:
            res = L.resources()
            cache = L.K.nbytes + sum(z.nbytes for z in L._zc)
            sd = L.state_dict()
            L2 = HybridExact(IN, M, D, "rff", LAM, 0, 1.0, False, force="dual")
            c3 = time.process_time()
            L2.load_state_dict(sd)
            c4 = time.process_time()
            same = bool(np.array_equal(L2.predict(x), L.predict(x)))
            del L2
            rows.append({"N": n, "persistent_bytes_h1": int(res["persistent_bytes"]), "cache_bytes": int(cache),
                         "chol_bytes": int(L.K.nbytes), "feature_cache_bytes": int(sum(z.nbytes for z in L._zc)),
                         "rss_gb": rss_gb(), "observe_cpu_s": c1 - c0, "W_recompute_cpu_s": c2 - c1,
                         "reload_cpu_s": c4 - c3, "reload_bit_identical": same})
            q = rows[-1]
            print(f"N={n:6d} persistent={q['persistent_bytes_h1']/1e6:8.2f} MB  caches={q['cache_bytes']/1e9:6.3f} GB "
                  f"(chol {q['chol_bytes']/1e9:.3f}, feat {q['feature_cache_bytes']/1e9:.3f})  rss={q['rss_gb']:.2f} GB  "
                  f"observe {q['observe_cpu_s']:.3f}s  W {q['W_recompute_cpu_s']:.3f}s  reload {q['reload_cpu_s']:.1f}s "
                  f"bit-identical {same}", flush=True)
    Ns = np.array([q["N"] for q in rows], float)
    fit = {}
    for key in ("observe_cpu_s", "W_recompute_cpu_s", "reload_cpu_s", "cache_bytes"):
        fit[key] = float(np.polyfit(np.log(Ns[1:]), np.log(np.array([q[key] for q in rows], float)[1:]), 1)[0])
    switch_N = (D * (D + 1) // 2 + D * M) / (IN + M)
    extrap = {}
    for DD in (4096, 65536, 262144):
        for NN in (64_000, 640_000):
            extrap[f"D{DD}_N{NN}"] = {"persistent_GB_raw": 8 * NN * (IN + M) / 1e9, "chol_GB": 8 * NN * NN / 1e9,
                                      "feature_cache_GB": 8 * NN * DD / 1e9,
                                      "primal_S_GB": 8 * DD * DD / 1e9,
                                      "h1_rule_switch_N": (DD * (DD + 1) // 2 + DD * M) / (IN + M)}
    out = {"check": "R2-CAP_on_H1_dual_growth", "D": D, "rows": rows, "loglog_slopes_vs_N": fit,
           "h1_switch_N_at_this_D": switch_N, "extrapolation": extrap, "wall_s": time.time() - t0,
           "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
    print("slopes:", json.dumps(fit))
    print("H1 switch-to-primal N at D=4096:", switch_N)
    for k, v in extrap.items():
        print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()})
    base = os.path.join(HERE, "R2-CAP_on_H1_dual_growth")
    with open(base + ".json.tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(base + ".json.tmp", base + ".json")


if __name__ == "__main__":
    main()
