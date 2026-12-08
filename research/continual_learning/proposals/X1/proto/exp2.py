"""Exp2 (hidden-subspace stream: d=32 ambient, k=2 relevant directions, 100 task shifts).
Tests representation growth by appending learned immutable views (AEN-1) and the three admission modes
(exact log backfill / reservoir estimate / zero-padding) against AEN-0 (random views only), an oracle-view AEN
(clearly labelled), dense RF ridge, and MLP baselines. Usage: exp2.py <seed> [comma-separated subset]"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from aen import AEN, TilingFamily  # noqa: E402
from aen_growth import AEN1  # noqa: E402
from baselines import MLPLearner, RFExact, train_joint_mlp  # noqa: E402
from common import eval_all, metrics, run_stream, save_json  # noqa: E402
from streams import stream_hidden_subspace  # noqa: E402

seed = int(sys.argv[1])
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
S = stream_hidden_subspace(seed)
tasks, d, k, U = S["tasks"], S["d"], S["k"], S["U"]
T = len(tasks)
yvar = float(np.var(np.concatenate([t["ytr"] for t in tasks])))
X = np.concatenate([t["Xtr"] for t in tasks]); y = np.concatenate([t["ytr"] for t in tasks])
P = dict(widths=[1.0, 0.5, 0.25], L=4, lam=1.0, n_rand=1, schedule=[3] + list(range(10, 100, 10)), res_size=2000,
         rf_ls=[8.0, 16.0], rf_lam=1e-2, mlp_lr=1e-3)
out = {"seed": seed, "yvar": yvar, "n_tasks": T, "hparams": P, "methods": {}}
# view normalisation statistics are taken from the FIRST task only (available at t=0, no peeking)
X0 = tasks[0]["Xtr"]


def rand_fams():
    rng = np.random.default_rng(seed * 17 + 3); fams = []
    for j in range(P["n_rand"]):
        Pj, _ = np.linalg.qr(rng.normal(size=(d, 2)))
        fams.append(TilingFamily(f"rand{j}", Pj, np.zeros(d), (X0 @ Pj).std(0), P["widths"], P["L"], seed=seed * 31 + j))
    return fams


def subspace_cos(V):
    """smallest principal cosine between span(V) and the true span(U)"""
    return float(np.linalg.svd(U.T @ V, compute_uv=False).min())


def record(name, learner, extra=None):
    if only and name not in only:
        return None
    t0 = time.time()
    R, dt = run_stream(learner, tasks)
    m = metrics(R, yvar); m["sec"] = time.time() - t0
    if hasattr(learner, "memory"):
        m["memory"] = learner.memory()
    if extra:
        m.update(extra(learner))
    m["R"] = R
    out["methods"][name] = m
    print(name, {kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in m.items() if kk not in ("R", "events")},
          flush=True)
    return learner


record("AEN_oracleview", AEN([TilingFamily("oracle", U, np.zeros(d), (X0 @ U).std(0), P["widths"], P["L"], 5)],
                             lam=P["lam"]))
record("AEN0_randviews", AEN(rand_fams(), lam=P["lam"]))


def growth_extra(L):
    acc = [e for e in L.events if e["accepted"]]
    return {"events": L.events, "n_admitted": len(acc),
            "subspace_cos_last": subspace_cos(L.last_V) if hasattr(L, "last_V") else None}


for mode in ("log", "res", "zero"):
    record(f"AEN1_{mode}", AEN1(rand_fams(), d, k, mode, seed=seed, lam=P["lam"], widths=P["widths"], L=P["L"],
                                schedule=P["schedule"], res_size=P["res_size"]), extra=growth_extra)
for ls in P["rf_ls"]:
    record(f"RFExact_D1478_ls{int(ls)}", RFExact(d, 1478, ls, P["rf_lam"], seed=seed))
record("MLP_seq", MLPLearner(d, seed=seed, lr=P["mlp_lr"]))
record("MLP_replay2k", MLPLearner(d, seed=seed, lr=P["mlp_lr"], replay_size=2000))
record("MLP_replayAll", MLPLearner(d, seed=seed, lr=P["mlp_lr"], replay_size=len(y)))
if not only or "MLP_joint" in only:
    t0 = time.time()
    pj = train_joint_mlp(d, X, y, seed=seed, steps=40000)
    e = eval_all(pj, tasks)
    out["methods"]["MLP_joint"] = {"final_mse_mean": float(np.mean(e)), "final_mse_worst": float(np.max(e)),
                                   "final_nmse_mean": float(np.mean(e) / yvar), "sec": time.time() - t0,
                                   "note": "offline joint training on all data (reference, not a CL method)"}
    print("MLP_joint", out["methods"]["MLP_joint"], flush=True)
save_json(out, os.path.join(HERE, "results", f"exp2_seed{seed}{'_' + '-'.join(only) if only else ''}.json"))
