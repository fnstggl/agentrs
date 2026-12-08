"""E2 — saturation of protected slots: learnability of new facts vs load, compared with the capacity predictions.

Single bank, no growth. Stream of tasks of `m` random facts; after each task the verified facts are protected.
Per task we record: nominal locked fraction rho, usage-weighted locked fraction rho_eff (locked weight mass of the
new task's footprints BEFORE writing), fraction of rows whose footprint is entirely locked (blocked), fraction of new
facts not learned (|err| > 1e-6 after the write), number of durable (protected) facts, max |V|.
Also measures slot-usage concentration (participation ratio N_eff) and the number of distinct addressing patterns.

usage: python exp_saturation.py --seed 0 [--n_sub 64]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

_HERE = "/workspace/agentrs-wt-clr/research/continual_learning/proposals/H2/proto"  # REPRO-1: builder proto dir (imports)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "..", "src")))
from slotmem import SlotMemLearner  # noqa: E402
from tracker import bits  # noqa: E402

RES = os.environ["REPRO_OUT"]  # REPRO-1: redirected output


def usage_stats(L: SlotMemLearner, rng, n: int = 20000) -> dict:
    X = rng.standard_normal((n, L.in_dim))
    idx, w, _ = L.banks[0].addr.address(X)
    N = L.banks[0].addr.N
    hits = np.bincount(idx.ravel(), weights=w.ravel(), minlength=N)
    p = hits / hits.sum()
    pr = 1.0 / float((p * p).sum())                   # participation ratio
    nz = p[p > 0]
    ent = float(np.exp(-(nz * np.log(nz)).sum()))
    fsig = {tuple(r) for r in np.sort(idx.reshape(n, -1), 1).tolist()}
    return {"N": N, "N_eff_participation": pr, "N_eff_entropy": ent, "frac_slots_ever_hit": float((hits > 0).mean()),
            "distinct_footprints_in_sample": len(fsig), "sample": n}


def run(seed: int, n_sub: int, heads: int, k: int, mode: str, m: int, load_max: float, weights: str) -> dict:
    rng = np.random.default_rng(10_000 + seed)
    L = SlotMemLearner(64, 1, n_sub=n_sub, heads=heads, k=k, lam=1e-10, mode=mode, refit_sweeps=0, seed=seed,
                       weights=weights, protect_policy="verified", verify_tol=1e-6)
    N = n_sub * n_sub
    n_tasks = int(math.ceil(load_max * N / m))
    rows = []
    allX, allY = [], []
    t0 = time.time()
    for t in range(n_tasks):
        X = rng.standard_normal((m, 64))
        Y = rng.standard_normal((m, 1))
        bank = L.banks[0]
        idx, w, _ = bank.addr.address(X)
        lk = bank.locked[idx.reshape(m, -1)]
        wf = w.reshape(m, -1)
        rho_eff = float((wf * lk).sum() / wf.sum())
        blocked = float(lk.all(1).mean())
        L.observe(X, Y)
        err = np.abs(L.predict(X) - Y).max(1)
        L.consolidate()
        if L.last_protected is not None:
            allX.append(L.last_protected[0]); allY.append(L.last_protected[1])
            L.last_protected = None
        rows.append({"t": t, "facts_seen": (t + 1) * m, "durable": int(L.stats["protected"]),
                     "rho": float(bank.locked.mean()), "rho_eff": rho_eff, "blocked": blocked,
                     "not_learned": float((err > 1e-6).mean()), "max_abs_V": float(np.abs(bank.V).max())})
    # final bitwise check of all protected probes
    if allX:
        X = np.concatenate(allX); Y = np.concatenate(allY)
        P = np.vstack([L.predict(X[s:s + 3001]) for s in range(0, len(X), 3001)])
        bit_ok = int((bits(P) == bits(Y)).all(1).sum())
        n_prot = len(X)
        maxdiff = float(np.abs(P - Y).max())
    else:
        bit_ok = n_prot = 0
        maxdiff = 0.0
    us = usage_stats(L, rng)
    # theory: footprint distinct-slot count
    log2_patterns = heads * (math.lgamma(N + 1) - math.lgamma(k + 1) - math.lgamma(N - k + 1)) / math.log(2)
    return {"seed": seed, "n_sub": n_sub, "N": N, "heads": heads, "k": k, "mode": mode, "weights": weights, "m": m,
            "rows": rows, "n_protected": n_prot, "n_bit_identical": bit_ok, "max_abs_diff_protected": maxdiff,
            "usage": us, "log2_addressing_patterns_upper": log2_patterns, "wall_s": time.time() - t0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_sub", type=int, default=64)
    ap.add_argument("--m", type=int, default=10)
    ap.add_argument("--configs", default="1x1,1x4,2x2,2x4,4x4,2x8")
    ap.add_argument("--modes", default="bitwise,nullspace")
    ap.add_argument("--weights", default="softmax")
    ap.add_argument("--load_max", type=float, default=1.2)
    a = ap.parse_args()
    out = []
    for cfg in a.configs.split(","):
        H, k = map(int, cfg.split("x"))
        for mode in a.modes.split(","):
            r = run(a.seed, a.n_sub, H, k, mode, a.m, a.load_max, a.weights)
            last = r["rows"][-1]
            print(cfg, mode, "durable", last["durable"], "bit_ok", r["n_bit_identical"], "/", r["n_protected"],
                  "rho", round(last["rho"], 3), "Neff", round(r["usage"]["N_eff_participation"]), "wall",
                  round(r["wall_s"], 1), flush=True)
            out.append(r)
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, f"saturation_n{a.n_sub}_{a.weights}_s{a.seed}.json")
    with open(path, "w") as f:
        json.dump(out, f, default=float)
    print("wrote", path)
