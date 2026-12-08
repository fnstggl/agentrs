"""E6 — does growth track novel information or experience count?

Stream 'recur': a pool of P base fact-sets (m facts each); T tasks, task t re-presents base set (t mod P) with input
jitter sigma (fresh jitter every time; test set = another fresh jitter of the same base facts). Novel information =
P*m facts; experiences = T*m samples. Compared with pure random facts (novel = experiences, from exp_facts).
Policies: PSM bitwise+grow with protect_policy 'verified' (protect every verified sample) vs 'novel_verified'
(protect only samples whose pre-write error exceeded novel_tol), and PSM-none.

usage: python exp_growth.py --seed 0 --policy novel_verified
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "..", "src")))
from slotmem import SlotMemLearner  # noqa: E402
from tracker import Tracked  # noqa: E402
from clr.core import BOUNDARIES, RunConfig, Stream, Task, run_stream  # noqa: E402
from clr.metrics import summarize  # noqa: E402

RES = os.path.join(_HERE, "results")


def recur_stream(T: int = 1000, P: int = 50, m: int = 10, d: int = 64, sigma: float = 0.05, seed: int = 0) -> Stream:
    r = np.random.default_rng(seed)
    BX = r.standard_normal((P, m, d))
    BY = r.standard_normal((P, m, 1))
    tasks = []
    for t in range(T):
        b = t % P
        xtr = BX[b] + sigma * r.standard_normal((m, d))
        xte = BX[b] + sigma * r.standard_normal((m, d))
        tasks.append(Task(t, "regression", xtr, BY[b].copy(), xte, BY[b].copy(), meta={"base": b}))
    return Stream(f"recur[T={T},P={P},m={m},sigma={sigma}]", tasks, d, 1, "regression",
                  meta={"novel_facts": P * m, "experiences": T * m})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policy", default="novel_verified")
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--novel_tol", type=float, default=0.1)
    ap.add_argument("--T", type=int, default=1000)
    a = ap.parse_args()
    st = recur_stream(T=a.T, sigma=a.sigma, seed=a.seed)
    mode = "none" if a.policy == "none" else "bitwise"
    L = SlotMemLearner(64, 1, n_sub=128, heads=2, k=4, lam=1e-6, mode=mode, refit_sweeps=1, grow=True,
                       rho_seal=0.5, seed=a.seed, protect_policy=("verified" if a.policy == "none" else a.policy),
                       verify_tol=0.1, novel_tol=a.novel_tol)
    tr = Tracked(L, max_probes=5000, seed=a.seed)
    growth = []

    def on_row(t, row):
        tr.check(t)
        res = L.resources()
        growth.append({"t": t, "experiences": (t + 1) * 10, "novel_facts_seen": min(t + 1, 50) * 10,
                       "locked": res["locked_slots_total"], "written": res["written_slots_total"],
                       "banks": res["n_banks"], "bytes_sparse": res["persistent_bytes_sparse"],
                       "bytes_dense": res["persistent_bytes"], "protected": res["protected_probes"],
                       "acc_seen_mean": float(np.nanmean(row[: t + 1])), "bit_ok": tr.log[-1]["frac_bit_identical"]
                       if tr.log[-1]["n_probes"] else None})
        print(json.dumps(growth[-1]), flush=True)

    t0 = time.time()
    r = run_stream(tr, st, BOUNDARIES, RunConfig(eval_every=50, curve_points=1, seed=a.seed), on_row=on_row)
    s = summarize(r)
    out = {"args": vars(a), "stream": st.name, "growth": growth, "probe_log": tr.log,
           "summary": {k: v for k, v in s.items() if k != "resources_final"}, "resources": r.resources[-1],
           "stats": {k: v for k, v in L.stats.items() if k not in ("blocked_by_task", "locked_frac_by_task")},
           "wall_s": time.time() - t0}
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, f"growth_{a.policy}_sig{a.sigma}_s{a.seed}.json"), "w") as f:
        json.dump(out, f, default=float)
    print("RESULT", a.policy, a.seed, growth[-1], "acc_final", s["acc_final"])
