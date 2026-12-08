"""E6: exact-protection capacity vs depth / width / sparse routing on the random-facts stream (T=100 x 10 facts).
Thm A4 prediction: plasticity collapses once the cumulative protected count reaches max_l (d_{l-1}+1) for dense nets
(independent of depth), and ~ sum_e (w_e + 1) for a fixed-router mixture of experts.
Usage: exp_capacity.py <config> <seed>   |   exp_capacity.py --queue <n_workers>
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from clr import streams as S  # noqa: E402
from clr.analytic import AnalyticLearner, FeatureMap  # noqa: E402
from clr.core import BOUNDARIES, RunConfig, run_stream  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "capacity")
CONFIGS = {
    "dense-w128-d1": dict(hidden=(128,)),
    "dense-w128-d2": dict(hidden=(128, 128)),
    "dense-w128-d4": dict(hidden=(128, 128, 128, 128)),
    "dense-w512-d1": dict(hidden=(512,)),
    "dense-w512-d2": dict(hidden=(512, 512)),
    "routed-16x64-d1": dict(routed=True, hidden=(64,)),
    "routed-16x64-d2": dict(routed=True, hidden=(64, 64)),
    "ft-w128-d2": dict(hidden=(128, 128), protect="none"),
    "analytic-D128": dict(analytic=127),
    "analytic-D512": dict(analytic=511),
    "analytic-D1040": dict(analytic=1039),
}


def run(cfg_name: str, seed: int) -> dict:
    import torch
    torch.set_num_threads(1)
    from learners import H3Learner, RoutedNSPLearner
    c = CONFIGS[cfg_name]
    stream = S.random_facts(100, 10, 64, 1, seed=seed)
    if "analytic" in c:
        L = AnalyticLearner(FeatureMap("relu", 64, c["analytic"], seed=seed), 1, lam=1e-6, name=cfg_name)
    elif c.get("routed"):
        L = RoutedNSPLearner(64, 1, False, cfg_name, n_planes=4, hidden=c["hidden"], seed=seed, lr=5e-3)
    else:
        L = H3Learner(64, 1, False, cfg_name, hidden=c["hidden"], seed=seed, lr=5e-3,
                      protect=c.get("protect", "exact"), protect_set="all")
    r = run_stream(L, stream, BOUNDARIES, RunConfig(seed=seed, epochs=40, batch_size=32, eval_every=10, curve_points=2))
    out = {"config": cfg_name, "seed": seed, "result": r.to_json(),
           "n_params": L.resources()["n_params_total"]}
    if hasattr(L, "audit_report"):
        out["audit"] = L.audit_report()
        out["log"] = L.log
    return out


def path_of(c, s):
    return os.path.join(OUT, f"{c}__{s}.json")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "--queue":
        n = int(sys.argv[2])
        jobs = [(c, s) for s in (0, 1, 2) for c in CONFIGS if not os.path.exists(path_of(c, s))]
        env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        running = []
        while jobs or running:
            while jobs and len(running) < n:
                c, s = jobs.pop(0)
                p = subprocess.Popen(["taskset", "-c", "48-55,96-103", sys.executable, __file__, c, str(s)], env=env,
                                     stdout=open(path_of(c, s) + ".log", "w"), stderr=subprocess.STDOUT)
                running.append((p, c, s, time.time()))
            time.sleep(2)
            for it in list(running):
                if it[0].poll() is not None:
                    running.remove(it)
                    print("done", it[1], it[2], it[0].returncode, round(time.time() - it[3]), flush=True)
    else:
        c, s = sys.argv[1], int(sys.argv[2])
        res = run(c, s)
        with open(path_of(c, s), "w") as f:
            json.dump(res, f)
