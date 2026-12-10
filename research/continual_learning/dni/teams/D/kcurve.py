"""Held-out score vs number of adaptation tapes k (critic's standing control): run the stream once, then for each k
adapt a deepcopy on the FIRST k adaptation tapes of every held-out capability and score its test split.
  PYTHONPATH=src:. python -m dni.teams.D.kcurve --arm eglp_clip_refine --preset mnist --seeds 0 1 2"""
import argparse
import copy
import json
import os

import numpy as np

from dni.teams.D.run_t2 import HERE, build, make_episode
from dni.teams.D.tier2.t2tape import nacc

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True)
ap.add_argument("--preset", default="calib")
ap.add_argument("--seeds", type=int, nargs="+", default=[0])
ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8])
a = ap.parse_args()
out = {}
for s in a.seeds:
    ep = make_episode(a.preset, s)
    L, _ = build(a.arm, ep, s)
    for t in ep.stream:
        L.learn(t["ctx"], t["x"], t["y"])
    res = {}
    for k in a.ks:
        g = {}
        for c in ep.heldout():
            L2 = copy.deepcopy(L)
            (getattr(L2, "adapt", None) or L2.learn)(c.ctx, c.adapt["x"][:k], c.adapt["y"][:k])
            p = np.asarray(L2.predict(c.ctx, c.test["x"]))
            g.setdefault(c.group, []).append(nacc(p, c.test["y"], ep.cfg["V"]))
        res[k] = {gr: float(np.mean(v)) for gr, v in g.items()}
        print(a.arm, a.preset, "seed", s, "k", k, " ".join(f"{gr}={v:.3f}" for gr, v in res[k].items()), flush=True)
    out[s] = res
path = os.path.join(HERE, "runs", f"kcurve_{a.arm}_{a.preset}.json")
json.dump({"arm": a.arm, "preset": a.preset, "seeds": a.seeds, "per_seed": out}, open(path, "w"), indent=1)
print("saved", path)
