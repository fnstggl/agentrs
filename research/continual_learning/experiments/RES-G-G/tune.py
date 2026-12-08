"""RES-G-G hyper-parameter selection on TUNING seed 100 only, at the 256 KiB budget, in-process (selection only).
<= 4 configurations per memory per base family; selection by mean dev_anchor final score over trained capabilities.

Run: PYTHONPATH=src taskset -c 48 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       /workspace/venvs/clr/bin/python experiments/RES-G-G/tune.py
Writes results/RES-G/g/tuning.json (atomic).
"""
import json
import os
import time

import numpy as np

from clr.bench import make
from clr.core import score
from clr.components.sparse_memory import build_memory

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "RES-G", "g", "tuning.json")
SEED, BUDGET = 100, 262144
# routed: cell width b is the main capacity knob (per-feature bytes 8 ((b+1)/2 + 2m)); lam / feat_scale barely moved
# the score in a first pass (results kept in results/RES-G/logs/g_tune.log), so the grid spends its 4 configs on b
GRIDS = {"routed": [{"lam": 0.1, "b": 8}, {"lam": 0.1, "b": 16}, {"lam": 0.1, "b": 32}, {"lam": 1e-3, "b": 16}],
         "hashmap": [{"sig_bits": b} for b in (8, 12, 16, 20)],
         "knn": [{"k": 1}, {"k": 5}],
         "rfridge": [{"lam": l} for l in (1e-3, 1e-1, 10.0)],
         "replay": [{"lr": 0.001}, {"lr": 0.003}]}
BASES = {"EB2": {"base": "E-B2"}, "EB4": {"base": "E-B4"}}


def run(base_cfg, memory, kw):
    ep = make("E-B12", base_cfg, SEED)
    L = build_memory({"in_dim": ep.in_dim, "out_dim": ep.out_dim, "kind": ep.kind}, seed=SEED, memory=memory,
                     budget_bytes=BUDGET, **kw)
    for e in ep.train_events:
        L.observe(e["x"], e["y"])
    s = [score(c.kind, L.predict(c.splits["dev_anchor"][0]), c.splits["dev_anchor"][1])
         for c in ep.capabilities if c.learned_at is not None]
    return float(np.mean(s)), int(L.resources()["persistent_bytes"])


def main():
    rows, sel = [], {}
    t0 = time.time()
    for bname, bcfg in BASES.items():
        for mem, grid in GRIDS.items():
            best = None
            for kw in grid:
                t = time.time()
                sc, pb = run(bcfg, mem, kw)
                rows.append({"base": bname, "memory": mem, "kwargs": kw, "dev_anchor_final_mean": sc,
                             "persistent_bytes": pb, "wall_s": time.time() - t})
                print(rows[-1], flush=True)
                if best is None or sc > best[0]:
                    best = (sc, kw)
            sel.setdefault(bname, {})[mem] = best[1]
    out = {"tuning_seed": SEED, "budget": BUDGET, "grids": GRIDS, "rows": rows, "selected": sel,
           "wall_s": time.time() - t0}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(OUT + ".tmp", OUT)
    print("selected", sel)


if __name__ == "__main__":
    main()
