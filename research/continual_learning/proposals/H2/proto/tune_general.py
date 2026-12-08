"""Hyper-parameter probe for PSM on the generalisation streams — TUNING SEED ONLY (100), short streams.
Evaluation seeds 0-2 are never used here. usage: python tune_general.py --stream comp --T 40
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
from exp_general import make_stream  # noqa: E402
from clr.analytic import AnalyticLearner, FeatureMap  # noqa: E402
from clr.core import BOUNDARIES, RunConfig, run_stream  # noqa: E402
from clr.metrics import summarize  # noqa: E402

GRID2 = [
    dict(n_sub=16, heads=8, k=8, tau=1.0, lam=1e-1, refit_sweeps=2),
    dict(n_sub=32, heads=8, k=8, tau=1.0, lam=1e-1, refit_sweeps=2),
    dict(n_sub=8, heads=16, k=4, tau=1.0, lam=1e-1, refit_sweeps=2),
    dict(n_sub=16, heads=16, k=8, tau=1.0, lam=1.0, refit_sweeps=2),
    dict(n_sub=32, heads=16, k=8, tau=1.0, lam=1e-1, refit_sweeps=2, write_rule="sgd", sgd_lr=0.5),
]
GRID3 = [
    dict(n_sub=64, heads=8, k=8, tau=1.0, lam=1.0, refit_sweeps=2),
    dict(n_sub=128, heads=8, k=8, tau=1.0, lam=1.0, refit_sweeps=2),
    dict(n_sub=128, heads=4, k=8, tau=0.3, lam=1.0, refit_sweeps=2),
    dict(n_sub=128, heads=4, k=8, tau=0.3, lam=10.0, refit_sweeps=4),
]
GRID = [
    dict(n_sub=128, heads=2, k=4, tau=0.1, lam=1e-2, refit_sweeps=2),
    dict(n_sub=128, heads=2, k=8, tau=0.1, lam=1e-2, refit_sweeps=2),
    dict(n_sub=128, heads=4, k=8, tau=0.1, lam=1e-2, refit_sweeps=2),
    dict(n_sub=128, heads=2, k=8, tau=0.03, lam=1e-2, refit_sweeps=2),
    dict(n_sub=128, heads=2, k=8, tau=0.3, lam=1e-2, refit_sweeps=2),
    dict(n_sub=128, heads=2, k=8, tau=0.1, lam=1e-1, refit_sweeps=2),
    dict(n_sub=64, heads=2, k=8, tau=0.1, lam=1e-2, refit_sweeps=2),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", default="comp")
    ap.add_argument("--T", type=int, default=40)
    ap.add_argument("--mode", default="bitwise")
    ap.add_argument("--verify_tol", type=float, default=0.25)
    ap.add_argument("--grid", type=int, default=1)
    ap.add_argument("--budget", type=int, default=0)
    a = ap.parse_args()
    grid = {1: GRID, 2: GRID2, 3: GRID3}[a.grid]
    st, held = make_stream(a.stream, 100, a.T)
    cls = st.kind == "classification"
    out = []
    cands = ([("analytic1k", None)] if a.grid == 1 else []) + [(f"psm{a.grid}.{i}", hp) for i, hp in enumerate(grid)]
    for name, hp in cands:
        t0 = time.time()
        if hp is None:
            L = AnalyticLearner(FeatureMap("relu", st.in_dim, 1023, seed=100), st.out_dim, lam=1.0,
                                classification=cls)
        else:
            L = SlotMemLearner(st.in_dim, st.out_dim, classification=cls, mode=a.mode, grow=True, rho_seal=0.5,
                               max_banks=16, seed=100, protect_policy="verified", verify_tol=a.verify_tol,
                               protect_budget=a.budget, **hp)
        r = run_stream(L, st, BOUNDARIES, RunConfig(eval_every=len(st.tasks), curve_points=1, seed=100))
        s = summarize(r)
        ho = float(np.mean([t.score(L.predict(t.x_test)) for t in held])) if held else None
        rec = {"name": name, "hp": hp, "acc_final": s["acc_final"], "learning_acc": s["learning_acc"],
               "forgetting_mean": s["forgetting_mean"], "heldout": ho, "banks": r.resources[-1].get("n_banks"),
               "wall": time.time() - t0}
        out.append(rec)
        print(json.dumps(rec), flush=True)
    with open(os.path.join(_HERE, "results", f"tune_{a.stream}_T{a.T}_{a.mode}_g{a.grid}_b{a.budget}.json"), "w") as f:
        json.dump(out, f)
