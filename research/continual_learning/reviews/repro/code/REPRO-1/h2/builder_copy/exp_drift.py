"""E5 — counterexamples / threats to retention in sparse memory layers (addressing drift and friends).

Part A  random-facts stream; every task's facts are recorded after training; later re-evaluated bitwise + address sets.
        Learners: PKM all-trainable AdamW (Meta-like), PKM all-trainable with FROZEN protected value rows,
        PKM values-only AdamW (wd 0.1), PKM values-only SGD, PSM none / bitwise / nullspace.
Part B  AdamW on values only: number of value rows changed OUTSIDE the batch footprint per step.
Part C  GEMM batch variance: PSM read path with BLAS matmul vs the batch-invariant kernel.
Part D  null-space-projected query-map updates: exact in R, not bitwise; top-k margin distribution.

usage: python exp_drift.py --part A --seed 0 [--tasks 300]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = "/workspace/agentrs-wt-clr/research/continual_learning/proposals/H2/proto"  # REPRO-1: builder proto dir (imports)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "..", "src")))

import slotmem  # noqa: E402
from slotmem import Addresser, SlotMemLearner, read_values  # noqa: E402
from tracker import Tracked, bits  # noqa: E402
from clr.core import BOUNDARIES, RunConfig, run_stream  # noqa: E402
from clr.metrics import summarize  # noqa: E402
from clr.streams import random_facts  # noqa: E402

RES = os.environ["REPRO_OUT"]  # REPRO-1: redirected output


def part_a(seed: int, T: int, n_sub: int = 128) -> dict:
    from baselines import PKMTorch
    st = random_facts(n_tasks=T, facts_per_task=10, in_dim=64, seed=seed)
    out = {}

    def mk(name):
        if name == "PKM-all-AdamW":
            return PKMTorch(64, 1, n_sub=n_sub, train="all", opt="adamw", lr=1e-3, value_lr=1e-2, wd=0.1, steps=100,
                            seed=seed), True
        if name == "PKM-all-AdamW+frozen-rows":
            return PKMTorch(64, 1, n_sub=n_sub, train="all", opt="adamw", lr=1e-3, value_lr=1e-2, wd=0.1, steps=100,
                            seed=seed, name="PKM[all,adamw,frozen-protected-rows]"), True
        if name == "PKM-values-AdamW":
            return PKMTorch(64, 1, n_sub=n_sub, train="values", opt="adamw", lr=1e-2, wd=0.1, steps=100,
                            seed=seed), True
        if name == "PKM-values-SGD":
            return PKMTorch(64, 1, n_sub=n_sub, train="values", opt="sgd", lr=1.0, wd=0.0, steps=30,
                            seed=seed), True
        mode = {"PSM-none": "none", "PSM-bitwise": "bitwise", "PSM-nullspace": "nullspace"}[name]
        return SlotMemLearner(64, 1, n_sub=n_sub, heads=2, k=4, lam=1e-10, mode=mode, refit_sweeps=1,
                              seed=seed), False

    for name in ["PSM-bitwise", "PSM-nullspace", "PSM-none", "PKM-values-SGD", "PKM-values-AdamW",
                 "PKM-all-AdamW+frozen-rows", "PKM-all-AdamW"]:
        L, is_pkm = mk(name)
        if is_pkm:
            tr = Tracked(L, record_all=True, addr_fn=L.address_np)
            if "frozen" in name:
                tr.on_protect = L.protect_rows
        else:
            def afn(X, L=L):
                idx, _, _ = L.banks[0].addr.address(X)
                return np.sort(idx.reshape(len(X), -1), axis=1)
            tr = Tracked(L, record_all=(name == "PSM-none"), addr_fn=afn)
        t0 = time.time()
        r = run_stream(tr, st, BOUNDARIES, RunConfig(eval_every=max(1, T // 6), curve_points=2, seed=seed),
                       on_row=lambda t, row: tr.check(t))
        s = summarize(r)
        out[name] = {"summary": {k: s[k] for k in ("acc_final", "acc_final_min", "learning_acc", "forgetting_mean",
                                                   "forgetting_max")},
                     "probe_log": tr.log, "resources": r.resources[-1], "wall_s": time.time() - t0}
        print(name, json.dumps(out[name]["summary"]), json.dumps(tr.log[-1]), flush=True)
    return out


def part_b(seed: int, n_sub: int = 128) -> dict:
    from baselines import PKMTorch
    st = random_facts(n_tasks=20, facts_per_task=10, in_dim=64, seed=seed)
    res = {}
    for opt, wd, lr in [("adamw", 0.1, 1e-2), ("adamw", 0.0, 1e-2), ("sgd", 0.0, 1.0)]:
        L = PKMTorch(64, 1, n_sub=n_sub, train="values", opt=opt, lr=lr, wd=wd, steps=20, seed=seed)
        L.track_offfoot = True
        for t in st.tasks:
            L.observe(t.x_train, t.y_train)
        ch = np.array(L.offfoot_changes)
        res[f"{opt},wd={wd}"] = {"steps": len(ch), "mean_offfoot_rows_changed": float(ch.mean()),
                                  "max": int(ch.max()), "footprint_max_rows": 10 * 2 * 4, "N": n_sub * n_sub,
                                  "first_steps": ch[:5].tolist(), "last_steps": ch[-5:].tolist()}
        print("B", opt, wd, res[f"{opt},wd={wd}"], flush=True)
    return res


def part_c(seed: int, n: int = 4000, n_sub: int = 256) -> dict:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 64))
    V = rng.standard_normal((n_sub * n_sub, 1))
    res = {}
    for kernel in ["blas_matmul", "batch_invariant"]:
        orig = slotmem.bi_matmul
        if kernel == "blas_matmul":
            slotmem.bi_matmul = lambda A, W: np.asarray(A, np.float64) @ W
        try:
            ad = Addresser(64, heads=2, n_sub=n_sub, dk=32, k=4, seed=seed)
            q_full = ad.query(X)
            i_full, w_full, _ = ad.address(X)
            y_full = read_values(V, i_full, w_full)
            q_one = np.vstack([ad.query(X[i:i + 1]) for i in range(n)])
            parts = [ad.address(X[s:s + 3]) for s in range(0, n, 3)]
            i3 = np.concatenate([p[0] for p in parts])
            w3 = np.concatenate([p[1] for p in parts])
            y3 = read_values(V, i3, w3)
            res[kernel] = {"frac_query_bits_differ_b1_vs_bN": float((bits(q_one) != bits(q_full)).any(1).mean()),
                           "frac_output_bits_differ_b3_vs_bN": float((bits(y3) != bits(y_full)).any(1).mean()),
                           "frac_topk_set_differ_b3_vs_bN": float((np.sort(i3.reshape(n, -1), 1) !=
                                                                    np.sort(i_full.reshape(n, -1), 1)).any(1).mean()),
                           "max_abs_output_diff": float(np.abs(y3 - y_full).max())}
        finally:
            slotmem.bi_matmul = orig
        print("C", kernel, res[kernel], flush=True)
    return res


def part_d(seed: int, n_sub: int = 256, m_probes: int = 32, n_updates: int = 200, rel_step: float = 0.05) -> dict:
    rng = np.random.default_rng(seed)
    d, H, dk = 64, 2, 32
    W0 = rng.standard_normal((d, H * dk)) / np.sqrt(d)
    Xp = rng.standard_normal((m_probes, d))
    Xn = rng.standard_normal((2000, d))                       # non-protected inputs
    V = rng.standard_normal((n_sub * n_sub, 1))
    Pn = np.eye(d) - Xp.T @ np.linalg.solve(Xp @ Xp.T, Xp)    # projector onto null(Xp) in input space
    ad0 = Addresser(d, H, n_sub, dk, 4, seed=seed, query_layers=[(W0, np.zeros(H * dk))])
    q0 = ad0.query(Xp)
    i0, w0, mg0 = ad0.address(Xp)
    y0 = read_values(V, i0, w0)
    in0, _, _ = ad0.address(Xn)
    W = W0.copy()
    traj = []
    for u in range(1, n_updates + 1):
        G = rng.standard_normal((d, H * dk))
        dW = Pn @ G
        dW *= rel_step * np.linalg.norm(W0) / np.linalg.norm(dW)
        W = W + dW
        if u in (1, 10, 50, 100, 200):
            ad = Addresser(d, H, n_sub, dk, 4, seed=seed, query_layers=[(W, np.zeros(H * dk))])
            q = ad.query(Xp)
            i1, w1, _ = ad.address(Xp)
            y1 = read_values(V, i1, w1)
            inn, _, _ = ad.address(Xn)
            traj.append({"updates": u, "max_abs_query_diff_probes": float(np.abs(q - q0).max()),
                         "frac_query_bits_differ": float((bits(q) != bits(q0)).any(1).mean()),
                         "frac_topk_changed_probes": float((np.sort(i1.reshape(m_probes, -1), 1) !=
                                                            np.sort(i0.reshape(m_probes, -1), 1)).any(1).mean()),
                         "frac_output_bits_differ": float((bits(y1) != bits(y0)).any(1).mean()),
                         "max_abs_output_diff": float(np.abs(y1 - y0).max()),
                         "frac_topk_changed_nonprotected": float((np.sort(inn.reshape(len(Xn), -1), 1) !=
                                                                  np.sort(in0.reshape(len(Xn), -1), 1)).any(1).mean())})
            print("D", traj[-1], flush=True)
    # margin distribution of the top-k decision on random inputs (how close addresses are to flipping)
    Xr = rng.standard_normal((50000, d))
    ad = Addresser(d, H, n_sub, dk, 4, seed=seed)
    _, _, mg = ad.address(Xr)
    mmin = mg.min(1)
    eps = [1e-15, 1e-12, 1e-9, 1e-6, 1e-4, 1e-3, 1e-2]
    marg = {f"P(margin<{e:g})": float((mmin < e).mean()) for e in eps}
    marg["n"] = len(mmin)
    marg["median_margin"] = float(np.median(mmin))
    print("D margins", marg, flush=True)
    rank_note = {"d_in": d, "null_space_dim_after_m_probes": {m: max(0, d - m) for m in (16, 32, 63, 64, 1000)}}
    return {"trajectory": traj, "margins": marg, "rank": rank_note}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", type=int, default=300)
    a = ap.parse_args()
    fn = {"A": lambda: part_a(a.seed, a.tasks), "B": lambda: part_b(a.seed), "C": lambda: part_c(a.seed),
          "D": lambda: part_d(a.seed)}[a.part]
    t0 = time.time()
    res = fn()
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, f"drift_{a.part}_s{a.seed}.json")
    with open(path, "w") as f:
        json.dump({"part": a.part, "seed": a.seed, "tasks": a.tasks, "wall_s": time.time() - t0, "result": res}, f,
                  indent=1, default=float)
    print("wrote", path)
