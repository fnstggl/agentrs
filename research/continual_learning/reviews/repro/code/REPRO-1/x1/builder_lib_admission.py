#!/usr/bin/env python
"""REPRO-1 builder-LIBRARY check of X1 exact admission (G1 with log backfill) using the builder's unmodified
proposals/X1/proto/aen.py (AEN, TilingFamily, joint_ridge_reference) and streams.stream_lowdim, driven by a harness
written by REPRO-1 (the builder has no experiment that checks admitted-family exactness numerically).

Protocol: first `n_tasks` tasks of stream_lowdim(seed); AEN-0 hat family (widths 0.5, 0.25); at task `t_admit` a
second family on a random 2-d view is admitted in mode 'log' or 'zero'; compare with (i) an AEN that had both families
from the start (same final ledger) and (ii) the builder's independent LSQR joint-ridge reference on the final ledger.
Usage: PYTHONPATH=src taskset -c 98 python .../builder_lib_admission.py --seeds 0 7
"""
import argparse, json, os, sys, time
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "proposals", "X1", "proto"))
from aen import AEN, TilingFamily, joint_ridge_reference  # noqa: E402
from streams import stream_lowdim  # noqa: E402
from clr.verify import numerical_env  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 7])
ap.add_argument("--n_tasks", type=int, default=40); ap.add_argument("--t_admit", type=int, default=20)
a = ap.parse_args()
rows = []
t00 = time.time()
for seed in a.seeds:
    S = stream_lowdim(seed)
    tasks, d = S["tasks"][: a.n_tasks], S["d"]
    base = lambda: TilingFamily("base", np.eye(d), np.zeros(d), np.ones(d), [0.5, 0.25], 1, seed=seed * 101 + 1, kind="hat")  # noqa: E731
    P2 = np.linalg.qr(np.random.default_rng([seed, 8]).standard_normal((d, 2)))[0]
    view = lambda: TilingFamily("view", P2, np.zeros(d), np.ones(2), [0.2, 0.1], 1, seed=seed * 101 + 2, kind="hat")  # noqa: E731
    X = np.concatenate([t["Xtr"] for t in tasks]); y = np.concatenate([t["ytr"] for t in tasks])
    Xte = [t["Xte"] for t in tasks]
    ref_model = AEN([base(), view()], lam=0.1)
    for t in tasks:
        ref_model.observe(t["Xtr"], t["ytr"])
    p_from_start = np.concatenate([ref_model.predict(x) for x in Xte])
    for mode in ("log", "zero"):
        t0 = time.time()
        m = AEN([base()], lam=0.1, keep_log=True)
        for i, t in enumerate(tasks):
            if i == a.t_admit:
                m.admit(view(), mode)
            m.observe(t["Xtr"], t["ytr"])
        p = np.concatenate([m.predict(x) for x in Xte])
        ref, info = joint_ridge_reference(m, X, y, Xte)
        ref = np.concatenate(ref)
        r = {"seed": seed, "mode": mode, "n_features": int(m.n_feat), "pred_scale": float(np.max(np.abs(ref))),
             "max_abs_diff_vs_from_start": float(np.max(np.abs(p - p_from_start))),
             "max_abs_diff_vs_lsqr_joint": float(np.max(np.abs(p - ref))), "lsqr": info,
             "solve": m.last_solve_info, "sec": time.time() - t0}
        rows.append(r); print(json.dumps(r), flush=True)
out = os.path.join(ROOT, "reviews", "repro", "code", "REPRO-1", "out", "x1_builder", "admission_builder_lib.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump({"rows": rows, "env": numerical_env(), "args": vars(a), "wall_s": time.time() - t00}, open(out, "w"), indent=1)
print("DONE")
