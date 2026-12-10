"""Light tuning of the monolithic conv control on dev seed 0, selected on the VAL split of trained tasks only
(held-out groups are never looked at). Usage: python -m dni.teams.D.tier2.tune_mono"""
import itertools, json, sys, time
import numpy as np
from . import t2tape as T2
from .controls import MonoLearner, token_features

ep = T2.make({}, 0)
V, L = ep.cfg["V"], ep.cfg["L"]
configs = [dict(lr=3e-3, joint_steps=6000), dict(lr=1e-3, joint_steps=12000), dict(lr=3e-3, joint_steps=12000, width=128),
           dict(lr=1e-3, joint_steps=12000, depth=6)]
out = []
for cfg in configs:
    t0 = time.process_time()
    m = MonoLearner(V, L, V, "conv", "joint", seed=0, **cfg)
    for t in ep.stream:
        m.learn(t["ctx"], t["x"], t["y"])
    res = {}
    for c in ep.trained():
        res.setdefault(c.group, []).append(T2.nacc(m.predict(c.ctx, c.val["x"]), c.val["y"], V))
    row = {"cfg": cfg, **{g: float(np.mean(v)) for g, v in res.items()}, "cpu_s": time.process_time() - t0}
    print(row, flush=True)
    out.append(row)
json.dump(out, open("dni/teams/D/runs/tune_mono.json", "w"), indent=1)
