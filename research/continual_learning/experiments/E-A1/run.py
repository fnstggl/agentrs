"""E-A1: numerical exactness of incremental analytic learners vs joint ridge (see MANIFEST.md)."""
import json, sys, time
import numpy as np
sys.path.insert(0, "src")
from clr import streams
from clr.analytic import FeatureMap, RidgeStats, RLSInverse, CholeskyRLS, ridge_joint

U64 = np.finfo(np.float64).eps / 2
CHECKS = [1_000, 10_000, 50_000, 200_000]


def synth(n, d, kappa, seed):
    r = np.random.default_rng(seed)
    U = np.linalg.qr(r.standard_normal((d, d)))[0]
    s = np.geomspace(1.0, 1.0 / np.sqrt(kappa), d)          # singular values of a row distribution
    Z = (r.standard_normal((n, d)) * s) @ U.T
    Wt = r.standard_normal((d, 3))
    return Z, Z @ Wt + 0.01 * r.standard_normal((n, 3))


def feat(n, d, seed):
    s = streams.compositional_nonlinear(n_tasks=max(1, n // 64) + 1, n_train=64, n_test=1, seed=seed)
    X = np.concatenate([t.x_train for t in s.tasks])[:n]
    Y = np.concatenate([t.y_train for t in s.tasks])[:n]
    fm = FeatureMap("relu", s.in_dim, d - 1, seed=seed)
    return fm(X), Y


def run(kind, d, lam, kappa, seed):
    n = CHECKS[-1]
    Z, Y = feat(n, d, seed) if kind == "feat" else synth(n, d, kappa, seed)
    Zte = Z[np.random.default_rng(seed + 99).choice(n, 1000, replace=False)]
    k = Y.shape[1]
    methods = {"ridge_f64": RidgeStats(d, k, lam), "ridge_f32": RidgeStats(d, k, lam, dtype=np.float32),
               "rlsinv_f64": RLSInverse(d, k, lam), "rlsinv_f32": RLSInverse(d, k, lam, dtype=np.float32)}
    if d <= 64:
        methods["cholrls_f64"] = CholeskyRLS(d, k, lam)
    out = []
    done = 0
    timing = {m: 0.0 for m in methods}
    for c in CHECKS:
        for m, obj in methods.items():
            if m == "cholrls_f64" and c > 10_000:
                continue                        # deviation D1 (MANIFEST): O(d^2) python per sample; capped at 1e4
            t0 = time.time()
            for a in range(done, c, 32):
                obj.update(Z[a:min(a + 32, c)], Y[a:min(a + 32, c)])
            timing[m] += time.time() - t0
        done = c
        Wref = ridge_joint(Z[:c], Y[:c], lam)
        A = Z[:c].T @ Z[:c] + lam * np.eye(d)
        ev = np.linalg.eigvalsh(A)
        kap = float(ev[-1] / ev[0])
        tol = 10 * kap * U64 * np.log2(c)
        pref = Zte @ Wref
        row = {"kind": kind, "d": d, "lam": lam, "kappa_target": kappa, "seed": seed, "n": c, "kappa_A": kap,
               "tol_f64": tol}
        for m, obj in methods.items():
            if m == "cholrls_f64" and c > 10_000:
                continue
            try:
                W = np.asarray(obj.W, np.float64)
                ok = bool(np.all(np.isfinite(W)))
            except np.linalg.LinAlgError:          # e.g. float32 Cholesky of an ill-conditioned A: a recorded failure
                W, ok = None, False
            row[f"{m}_failed"] = not ok
            row[f"{m}_relW"] = float(np.linalg.norm(W - Wref) / np.linalg.norm(Wref)) if ok else float("inf")
            row[f"{m}_relpred"] = (float(np.max(np.abs(Zte @ W - pref)) / np.max(np.abs(pref)))
                                   if ok else float("inf"))
        out.append(row)
        with open("results/E-A1/rows.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    for m in methods:
        out[-1][f"{m}_seconds"] = timing[m]
    out[-1]["persistent_bytes_ridge_f64"] = d * d * 8 + d * k * 8
    return out


if __name__ == "__main__":
    rows = []
    for seed in [int(a) for a in sys.argv[1:]] or (0, 1, 2):
        for lam in (1e-2, 1.0):
            rows += run("feat", 64, lam, None, seed)
            rows += run("feat", 256, lam, None, seed)
        for kappa in (1e2, 1e6, 1e10):
            rows += run("synth", 64, 1e-2, kappa, seed)
    json.dump(rows, open("results/E-A1/rows_" + ("_".join(sys.argv[1:]) or "all") + ".json", "w"), indent=0)
