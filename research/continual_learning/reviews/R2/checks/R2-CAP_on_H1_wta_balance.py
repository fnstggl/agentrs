"""R2-CAP check on H1 T3(e)/P12: does SPARSITY lower capacity, or do H1's unbalanced WTA winners?

H1 (E2-wta, post hoc P12): at fixed D, smaller k lowers the eps-capacity (D = 1024: k = 8 -> 0.5 D, k = 32 -> 0.9 D;
D = 4096: k = 8 -> 0.5 D, k = 32 -> 0.75 D), explained by "rarely-winning units" of WTA over a random projection with
random thresholds; H1 asks for "a registered retest with balanced (fixed-rate) winners".  This is that retest.

Facts as in E2 (x ~ N(0, I_64), y ~ N(0, 1)); exact ridge (dense S, Cholesky; = H1's sparse LU in exact arithmetic),
lam = 1e-6; eps-capacity = largest rho in the grid with >= 99% of stored facts at relative squared error <= 1e-2.
Feature maps, D = 1024, k in {8, 32, 128}:
  h1_wta      H1's WTAFeatures (read-only import): top-k of xP + c, c ~ N(0, 0.25), values max(h, 0)
  wta_bal     top-k of xP with unit-norm columns and c = 0 (every unit wins at the same rate for isotropic x),
              values = the winning projections (no ReLU needed: winners are the k largest)
  rand_supp   k units chosen by a hash of the input (uniformly random supports), Gaussian values (fixed per input)
Also reported: units ever active, numerical rank of Z (tol 1e-10 * s_max) and s_min^2 at N = 0.9 D, max/min win rate.
Run: taskset -c 49, 1 thread, ~3-5 CPU-min.
"""
import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "proposals/H1/proto"))
import numpy as np  # noqa: E402
from scipy import linalg as sla  # noqa: E402
from hdam import WTAFeatures  # noqa: E402

IN, LAM, EPS = 64, 1e-6, 1e-2
RHOS = [0.25, 0.5, 0.75, 0.9, 1.0]


def feats(kind, D, k, seed):
    if kind == "h1_wta":
        f = WTAFeatures(IN, D, k, seed)
        return lambda X: f(X).toarray()
    if kind == "wta_bal":
        r = np.random.default_rng(seed + 4242)
        P = r.standard_normal((IN, D)); P /= np.linalg.norm(P, axis=0, keepdims=True)

        def g(X):
            H = X @ P
            idx = np.argpartition(-H, k - 1, axis=1)[:, :k]
            Z = np.zeros_like(H)
            np.put_along_axis(Z, idx, np.take_along_axis(H, idx, axis=1), axis=1)
            return Z
        return g
    if kind == "rand_supp":
        def g(X):
            Z = np.zeros((len(X), D))
            for i, x in enumerate(X):
                s = int.from_bytes(np.ascontiguousarray(x).tobytes()[:8], "little") ^ (seed * 0x9E3779B1)
                rr = np.random.default_rng(s & 0xFFFFFFFFFFFF)
                Z[i, rr.choice(D, size=k, replace=False)] = rr.standard_normal(k)
            return Z
        return g
    raise ValueError(kind)


def run(kind, D, k, seed):
    r = np.random.default_rng(10_000 + seed)
    Nmax = int(max(RHOS) * D)
    X = r.standard_normal((Nmax, IN)); Y = r.standard_normal((Nmax, 1))
    Z = feats(kind, D, k, seed)(X)
    rows, cap = [], 0.0
    for rho in RHOS:
        N = int(rho * D)
        Zn = Z[:N]
        A = Zn.T @ Zn; A[np.diag_indices(D)] += LAM
        W = sla.cho_solve(sla.cho_factor(A, lower=True, check_finite=False), Zn.T @ Y[:N], check_finite=False)
        e = ((Zn @ W - Y[:N]) ** 2).ravel()
        frac = float((e <= EPS).mean())
        rows.append({"rho": rho, "mean_err": float(e.mean()), "frac_le_eps": frac})
        if frac >= 0.99:
            cap = max(cap, rho)
    N9 = int(0.9 * D)
    sv = np.linalg.svd(Z[:N9], compute_uv=False)
    active = (np.abs(Z[:N9]) > 0).sum(0)
    return {"kind": kind, "D": D, "k": k, "seed": seed, "eps_capacity_rho": cap, "rows": rows,
            "units_ever_active_at_0.9D": int((active > 0).sum()),
            "numerical_rank_at_0.9D": int((sv > 1e-10 * sv[0]).sum()), "smin2_at_0.9D": float(sv[-1] ** 2),
            "win_rate_max_over_mean": float(active.max() / max(active.mean(), 1e-12)),
            "frac_units_win_rate_below_10pct_of_mean": float((active < 0.1 * active.mean()).mean())}


def main():
    t0 = time.time()
    out = {"check": "R2-CAP_on_H1_wta_balance", "lam": LAM, "eps": EPS, "runs": []}
    lines = []
    for kind in ("h1_wta", "wta_bal", "rand_supp"):
        for k in (8, 32, 128):
            rs = [run(kind, 1024, k, s) for s in (0, 1, 2)]
            out["runs"].extend(rs)
            line = (f"{kind:9s} D=1024 k={k:3d}: eps-capacity {[r['eps_capacity_rho'] for r in rs]} D; "
                    f"frac<=1e-2 @0.9D {[round(r['rows'][3]['frac_le_eps'], 3) for r in rs]}; "
                    f"active units @0.9D {[r['units_ever_active_at_0.9D'] for r in rs]}; rank {[r['numerical_rank_at_0.9D'] for r in rs]}; "
                    f"smin^2 {[f'{r['smin2_at_0.9D']:.1e}' for r in rs]}; units <10% mean rate {[round(r['frac_units_win_rate_below_10pct_of_mean'], 3) for r in rs]}")
            print(line, flush=True)
            lines.append(line)
    out["wall_s"] = time.time() - t0
    base = os.path.join(HERE, "R2-CAP_on_H1_wta_balance")
    with open(base + ".json.tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(base + ".json.tmp", base + ".json")
    with open(base + ".out", "w") as f:
        f.write("\n".join(lines) + f"\n(total {out['wall_s']:.0f}s)\n")


if __name__ == "__main__":
    main()
