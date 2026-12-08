"""E1 — random facts at scale (10^4 and 10^5 facts, 1000 task shifts): exact retention + capacity + resources.

usage: python exp_facts.py --learner psm_bitwise_grow --facts_per_task 10 --tasks 1000 --seed 0 --n_sub 256
Learners: psm_bitwise_grow, psm_bitwise, psm_nullspace, psm_none, analytic, mlp_replay.
Bytes-matched baselines take --match_bytes (bytes of the PSM run to match).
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

from slotmem import SlotMemLearner  # noqa: E402
from tracker import Tracked  # noqa: E402
from clr.analytic import AnalyticLearner, FeatureMap  # noqa: E402
from clr.core import BOUNDARIES, RunConfig, run_stream  # noqa: E402
from clr.metrics import summarize  # noqa: E402
from clr.streams import random_facts  # noqa: E402

RES = os.environ["REPRO_OUT"]  # REPRO-1: redirected output


def fact_recall(learner, stream, tol: float = 0.1) -> dict:
    """Per-fact recall at the end: |y_hat - y| <= tol * std(y) (std = 1)."""
    X = np.concatenate([t.x_test for t in stream.tasks])
    Y = np.concatenate([t.y_test for t in stream.tasks]).reshape(len(X), -1)
    P = np.vstack([learner.predict(X[s:s + 8192]) for s in range(0, len(X), 8192)]).reshape(len(X), -1)
    err = np.abs(P - Y).max(1)
    T = len(stream.tasks)
    m = len(X) // T
    first = err[: (T // 10) * m]
    last = err[-(T // 10) * m:]
    return {"n_facts": int(len(X)), "recall@0.1": float((err <= tol).mean()), "recall@1e-6": float((err <= 1e-6).mean()),
            "recall_first10pct_tasks@0.1": float((first <= tol).mean()),
            "recall_last10pct_tasks@0.1": float((last <= tol).mean()), "median_abs_err": float(np.median(err))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learner", required=True)
    ap.add_argument("--tasks", type=int, default=1000)
    ap.add_argument("--facts_per_task", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_sub", type=int, default=256)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--rho_seal", type=float, default=0.5)
    ap.add_argument("--match_bytes", type=int, default=0)
    ap.add_argument("--gate", default="sig")
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    st = random_facts(n_tasks=a.tasks, facts_per_task=a.facts_per_task, in_dim=64, seed=a.seed)
    lr = a.learner
    if lr.startswith("psm"):
        mode = {"psm_bitwise_grow": "bitwise", "psm_bitwise": "bitwise", "psm_nullspace": "nullspace",
                "psm_none": "none"}[lr]
        L = SlotMemLearner(64, 1, n_sub=a.n_sub, heads=a.heads, k=a.k, lam=1e-10, mode=mode, refit_sweeps=1,
                           grow=(lr == "psm_bitwise_grow"), rho_seal=a.rho_seal, max_banks=16, gate=a.gate,
                           seed=a.seed)
        tr = Tracked(L, record_all=(mode == "none"), max_probes=20000, seed=a.seed)
    elif lr == "analytic":
        # persistent bytes = 8 (d^2 + d): pick d to match
        d = int(np.sqrt(a.match_bytes / 8.0)) if a.match_bytes else 1024
        d = min(d, 1024)          # compute cap on the shared lane (O(d^3) re-solves); capacity is d facts anyway
        L = AnalyticLearner(FeatureMap("relu", 64, d - 1, seed=a.seed), 1, lam=1e-6, name=f"analytic[relu{d}]")
        tr = Tracked(L, record_all=True, max_probes=20000, seed=a.seed)
    elif lr == "mlp_replay":
        from baselines import MLPReplay
        h, buf = MLPReplay.size_for_bytes(64, 1, a.match_bytes or 4_000_000)
        L = MLPReplay(64, 1, hidden=h, buffer=buf, lr=1e-3, steps=5, seed=a.seed)
        tr = Tracked(L, record_all=True, max_probes=20000, seed=a.seed)
    else:
        raise ValueError(lr)
    t0 = time.time()
    r = run_stream(tr, st, BOUNDARIES, RunConfig(eval_every=a.eval_every, curve_points=1, seed=a.seed),
                   on_row=lambda t, row: (tr.check(t), print(t, json.dumps(tr.log[-1]), flush=True)))
    s = summarize(r)
    rec = fact_recall(tr, st)
    out = {"args": vars(a), "stream": st.name, "learner": L.name,
           "summary": {k: v for k, v in s.items() if k != "resources_final"},
           "recall": rec, "probe_log": tr.log, "resources": r.resources, "eval_rows": r.eval_rows,
           "R_final": r.R[-1].tolist(), "wall_s": time.time() - t0}
    if isinstance(L, SlotMemLearner):
        out["stats"] = {k: v for k, v in L.stats.items() if k not in ("blocked_by_task", "locked_frac_by_task")}
        out["blocked_by_task"] = L.stats["blocked_by_task"]
        out["locked_frac_by_task"] = L.stats["locked_frac_by_task"]
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, f"facts_{lr}_T{a.tasks}_m{a.facts_per_task}_n{a.n_sub}_s{a.seed}{a.tag}.json")
    with open(path, "w") as f:
        json.dump(out, f, default=float)
    print("SUMMARY", lr, json.dumps(rec), json.dumps(r.resources[-1], default=float), "wall", time.time() - t0)
    print("wrote", path)


if __name__ == "__main__":
    main()
