"""R2-CAP check on X2: candidate statistics, fast-path compute and query compute vs number of input variables V.

X2 (F3, §2.4, C-X2-7): candidate groups C(V, <=k) are "the main scaling cost"; stored statistics "grow ~d^3";
"inference cost O(#candidate groups) + O(top) look-ups per output"; active model proportional to mechanisms.
This script measures X2's own LACE class (read-only import; dense int64 counts N_features x d_out x K) on X2's
world layout (V-1 ternary state variables + ternary action, d_out = V-1 outputs, K = 3, order 3) for growing V:
  allocated bytes, X2-accounting stored counts, active-model numbers,
  CPU of one fast-path update (batch of 100 samples, = one task) and per sample,
  CPU of scores() (structure evidence, recomputed over ALL statistics after every update in the prototype),
  CPU of one single-sample query right after an update (what an online agent pays per decision).
Then evaluates the closed-form counts at V = 100, 300, 1000 (k = 3, ternary) and fits growth exponents.
Run: taskset -c 49, 1 thread, ~2-4 CPU-min.
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../proposals/X2/proto")))
from world import FactoredWorld  # noqa: E402
from lace import LACE  # noqa: E402


def cells_formula(V, k=3, c=3):
    return sum(math.comb(V, r) * c ** r for r in range(k + 1))


def groups_formula(V, k=3):
    return sum(math.comb(V, r) for r in range(k + 1))


def cpu(f, reps=1):
    t0 = time.process_time()
    for _ in range(reps):
        r = f()
    return (time.process_time() - t0) / reps, r


def main():
    rows = []
    for V in (7, 11, 16, 21, 26, 31, 41):
        d = V - 1
        w = FactoredWorld(d=d, K=3, A=3, n_parents=2, noise=0.1, seed=0)
        rng = np.random.default_rng(1)
        m = LACE(w.card, d, 3, order=3)
        X, Y, _ = w.sample(w.sample_task(rng), 100, rng)
        m.update(X, Y)                                   # warm-up
        X, Y, _ = w.sample(w.sample_task(rng), 100, rng)
        t_upd, _ = cpu(lambda: m.update(X, Y))
        m._cache_n = None
        t_sc, _ = cpu(m.scores)
        x1 = X[:1]
        m.update(X[:1], Y[:1])                           # one online observation invalidates the evidence cache
        t_q, _ = cpu(lambda: m.predict(x1))              # first query after it: recompute scores + BMA
        t_q2, _ = cpu(lambda: m.predict(x1), reps=3)     # cached scores: cell indices for all groups + top-8 BMA
        G = len(m.D.groups)
        row = {"V": V, "d_out": d, "groups": G, "features": int(m.D.N), "allocated_MB": m.C.nbytes / 1e6,
               "x2_stored_counts": int(m.D.N * d * 3), "active_model_numbers": 27 * 3 * d,
               "fast_path_increments_per_sample": G * d,
               "update_cpu_s_per_100": t_upd, "scores_cpu_s": t_sc,
               "query_after_update_cpu_s": t_q, "query_cached_cpu_s": t_q2}
        rows.append(row)
        print(f"V={V:3d} groups={G:6d} feats={m.D.N:8d} alloc={row['allocated_MB']:8.1f} MB "
              f"stats={row['x2_stored_counts']:>12,} active={row['active_model_numbers']:5d} "
              f"update/100={t_upd*1e3:8.1f} ms scores={t_sc*1e3:8.1f} ms query(after update)={t_q*1e3:8.1f} ms "
              f"query(cached)={t_q2*1e3:6.2f} ms", flush=True)
        del m
    Vs = np.array([r["V"] for r in rows], float)
    fits = {}
    for key in ("x2_stored_counts", "update_cpu_s_per_100", "scores_cpu_s", "query_after_update_cpu_s"):
        y = np.array([r[key] for r in rows], float)
        fits[key] = float(np.polyfit(np.log(Vs[-4:]), np.log(y[-4:]), 1)[0])
    proj = []
    for V in (100, 300, 1000):
        cells = cells_formula(V); d = V - 1
        proj.append({"V": V, "groups": groups_formula(V), "features": cells, "stored_counts": cells * d * 3,
                     "int64_GB": cells * d * 3 * 8 / 1e9, "int32_GB": cells * d * 3 * 4 / 1e9,
                     "active_model_numbers": 81 * d, "fast_path_increments_per_sample": groups_formula(V) * d,
                     "dense_cov_GB_same_bytes_equiv_d": math.sqrt(cells * d * 3)})
    for p in proj:
        print(f"PROJECTION V={p['V']}: groups={p['groups']:,} features={p['features']:,} counts={p['stored_counts']:.3e} "
              f"= {p['int64_GB']:.1f} GB int64 / {p['int32_GB']:.1f} GB int32; active model {p['active_model_numbers']:,}; "
              f"fast-path increments/sample {p['fast_path_increments_per_sample']:.3e}; "
              f"same memory = dense float64 covariance of d={p['dense_cov_GB_same_bytes_equiv_d']:.0f}")
    print("log-log slopes vs V (last 4 points):", json.dumps(fits))
    out = {"check": "R2-CAP_on_X2_candidate_scaling", "rows": rows, "slopes_vs_V": fits, "projection": proj}
    base = os.path.join(HERE, "R2-CAP_on_X2_candidate_scaling")
    with open(base + ".json.tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(base + ".json.tmp", base + ".json")


if __name__ == "__main__":
    main()
