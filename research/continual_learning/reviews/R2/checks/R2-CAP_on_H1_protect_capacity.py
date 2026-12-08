"""R2-CAP check on H1 (HDAM): what does bit-exact protection in the routed block memory cost in capacity/plasticity?

H1 (T7, E9, §8.3): the fixed-router block memory is "the only mechanism in this study with a 'forgetting impossible'
guarantee": 0 mismatches over ~7.6e5 bit comparisons while 10^6 new facts were streamed (D = 65,536, b = 256,
32 of 256 blocks protected, protected blocks reject new samples).  E9 reports the protected facts only.

Part 1 (E9 replication, smaller stream): what happens to the OLD facts that were not in the 32 protected blocks, and
to the new facts?  RoutedBlockMemory(64, 1, bits=8, b=256, relu, lam=1e-3) = H1's E9 configuration, 20,000 stored
Gaussian facts, protect 32 blocks, stream 200,000 new facts; per checkpoint: protected facts bit-identical?, mean
relative squared retrieval error e of unprotected old facts, of protected facts, of the newest 10,000 facts, and the
fraction of new samples rejected.

Part 2 (task-level protection, 1,000-shift extrapolation): a stream of tasks (500 facts each); after each task the
blocks holding that task's facts are protected (the only way H1's mechanism makes a task bit-exact).  Two input
regimes: isotropic keys (every task covers the whole input space) and localised tasks (keys ~ N(mu_t, 0.5^2 I),
mu_t random, ||mu_t|| ~ 3).  Logged per task: fraction of that task's samples rejected (= plasticity lost), protected
blocks, retrieval error of the task's own facts.  bits = 8 (256 blocks), b = 64 (D = 16,384).
Run: taskset -c 49, 1 thread, ~3-6 CPU-min.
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
from hdam import RoutedBlockMemory  # noqa: E402  (H1's class, read-only)

IN = 64


def bits_of(p):
    return np.ascontiguousarray(p).view(np.int64)


def rel_err(p, y):
    return ((p - y) ** 2).ravel() / 1.0     # Var(y) = 1


def part1(seed, n_store=20_000, n_stream=200_000, chunk=20_000):
    r = np.random.default_rng(seed)
    L = RoutedBlockMemory(IN, 1, 8, 256, "relu", 1e-3, seed)
    X = r.standard_normal((n_store, IN)); Y = r.standard_normal((n_store, 1))
    L.observe(X, Y)
    blk = L.router(X)
    prot = np.unique(blk)[:32]
    sel = np.isin(blk, prot)
    p_before = L.predict(X)
    e0 = rel_err(p_before, Y)
    L.protect(prot)
    p0 = bits_of(p_before[sel])
    rows = [{"streamed": 0, "rejected_frac": 0.0, "prot_bit_identical": True,
             "e_prot": float(e0[sel].mean()), "e_unprot_old": float(e0[~sel].mean()),
             "frac_unprot_old_le_1e-2": float((e0[~sel] <= 1e-2).mean()), "e_new_recent": None}]
    Xr = Yr = None
    for s in range(0, n_stream, chunk):
        Xn = r.standard_normal((chunk, IN)); Yn = r.standard_normal((chunk, 1))
        rej0 = L.rejected
        L.observe(Xn, Yn)
        p = L.predict(X)
        e = rel_err(p, Y)
        keep = ~np.isin(L.router(Xn), prot)
        en = rel_err(L.predict(Xn[keep][:10_000]), Yn[keep][:10_000])
        rows.append({"streamed": s + chunk, "rejected_frac": (L.rejected - rej0) / chunk,
                     "prot_bit_identical": bool((bits_of(p[sel]) == p0).all()),
                     "e_prot": float(e[sel].mean()), "e_unprot_old": float(e[~sel].mean()),
                     "frac_unprot_old_le_1e-2": float((e[~sel] <= 1e-2).mean()),
                     "e_new_recent": float(en.mean()), "frac_new_recent_le_1e-2": float((en <= 1e-2).mean())})
        print(f"  part1 s{seed} streamed={s+chunk:,} rej={rows[-1]['rejected_frac']:.3f} prot_bitid={rows[-1]['prot_bit_identical']} "
              f"e_prot={rows[-1]['e_prot']:.2e} e_unprot_old={rows[-1]['e_unprot_old']:.3f} "
              f"(<=1e-2: {rows[-1]['frac_unprot_old_le_1e-2']:.3f}) e_new={rows[-1]['e_new_recent']:.3f}", flush=True)
    return {"seed": seed, "n_store": n_store, "n_protected_facts": int(sel.sum()), "n_protected_blocks": 32,
            "D": L.D, "rows": rows}


def part2(seed, regime, n_tasks=300, n_per=500):
    r = np.random.default_rng(seed + 50)
    L = RoutedBlockMemory(IN, 1, 8, 64, "relu", 1e-3, seed)
    log = []
    for t in range(n_tasks):
        if regime == "isotropic":
            X = r.standard_normal((n_per, IN))
        else:
            mu = r.standard_normal(IN); mu *= 3.0 / np.linalg.norm(mu)
            X = mu + 0.5 * r.standard_normal((n_per, IN))
        Y = r.standard_normal((n_per, 1))
        rej0 = L.rejected
        L.observe(X, Y)
        rej = (L.rejected - rej0) / n_per
        blk = np.unique(L.router(X))
        acc_mask = ~np.isin(L.router(X), list(L.protected)) if L.protected else np.ones(n_per, bool)
        e = rel_err(L.predict(X), Y)
        L.protect(blk)
        log.append({"task": t + 1, "rejected_frac": rej, "protected_blocks": len(L.protected),
                    "own_e_mean": float(e.mean()), "own_frac_le_1e-2": float((e <= 1e-2).mean()),
                    "accepted": int(acc_mask.sum())})
        if (t + 1) in (1, 2, 5, 10, 20, 50, 100, 200, 300):
            print(f"  part2 {regime} s{seed} task {t+1}: rejected {rej:.3f} protected blocks {len(L.protected)}/256 "
                  f"own e {e.mean():.3f} own<=1e-2 {(e <= 1e-2).mean():.3f}", flush=True)
    first90 = next((g["task"] for g in log if g["rejected_frac"] >= 0.9), None)
    return {"seed": seed, "regime": regime, "log": log, "first_task_with_ge_90pct_rejected": first90}


def main():
    t0 = time.time()
    out = {"check": "R2-CAP_on_H1_protect_capacity", "part1": [], "part2": []}
    for s in (0, 1, 2):
        out["part1"].append(part1(s))
    for regime in ("isotropic", "localised"):
        for s in (0, 1, 2):
            out["part2"].append(part2(s, regime))
    out["wall_s"] = time.time() - t0
    base = os.path.join(HERE, "R2-CAP_on_H1_protect_capacity")
    with open(base + ".json.tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(base + ".json.tmp", base + ".json")
    print(f"total {out['wall_s']:.0f}s")


if __name__ == "__main__":
    main()
