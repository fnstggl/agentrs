"""RES-G-EB7 hyper-parameter selection on the E-B7 TUNING seed 100 only (manifest E-B7: tuning seeds 100-199,
<= 8 configurations per method, selection by dev_anchor final mean). In-process (no evaluator): selection only.

Run (from research/continual_learning):
  PYTHONPATH=src taskset -c 48 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /workspace/venvs/clr/bin/python experiments/RES-G-EB7/tune.py
Writes results/RES-G/eb7_tuning.json (atomic).
"""
import itertools
import json
import os
import time

import numpy as np

from clr.bench import make
from clr.core import score
from clr.components.learners import ExpansionLearner

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "RES-G", "eb7_tuning.json")
TUNE_SEED = 100
ARMS = {"fixed": ("fixed", {}), "zerofill": ("zerofill", {}), "certzero": ("certzero", {}),
        "backfill": ("backfill", {}), "approx": ("approx", {}), "approx-ungated": ("approx", {"old_tol_rel": 1e9}),
        "residual": ("residual", {}), "residual_gated": ("residual_gated", {}), "joint": ("joint", {})}
GRID = [{"cand_width": w, "min_dev_gain": g} for w, g in itertools.product((64, 128), (0.1, 0.2))]


def run_one(variant, mode, kw):
    ep = make("E-B7", {"history_mode": mode}, TUNE_SEED)
    L = ExpansionLearner(ep.in_dim, ep.out_dim, "regression", variant=variant, seed=TUNE_SEED, **kw)
    for e in ep.train_events:
        L.observe(e["x"], e["y"])
    fin = [score("regression", L.predict(c.splits["dev_anchor"][0]), c.splits["dev_anchor"][1])
           for c in ep.capabilities]
    return float(np.mean(fin))


def main():
    rows, best = [], {}
    t0 = time.time()
    for arm, (variant, extra) in ARMS.items():
        grid = [{}] if variant == "fixed" else GRID
        for g in grid:
            kw = {**extra, **g}
            s = {m: run_one(variant, m, kw) for m in ("zero", "overlap")}
            rows.append({"arm": arm, "variant": variant, "kwargs": kw, "dev_anchor_final_mean": s,
                         "selection_score": float(np.mean(list(s.values())))})
            print(rows[-1], flush=True)
        cand = [r for r in rows if r["arm"] == arm]
        best[arm] = max(cand, key=lambda r: r["selection_score"])["kwargs"]
    out = {"tuning_seed": TUNE_SEED, "grid": GRID, "rows": rows, "selected": best, "wall_s": time.time() - t0,
           "rule": "max mean dev_anchor final score over all capabilities, averaged over history_mode zero/overlap"}
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, OUT)
    print("selected", best)


if __name__ == "__main__":
    main()
