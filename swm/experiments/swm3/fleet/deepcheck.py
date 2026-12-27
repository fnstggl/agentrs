"""Why does an editor that trains networks better edit researchers worse? The prepared editors, at a mark and at their start, on the same new editing tasks: practice recipients
(grown_*) with the practised length (16) and the tested length (32), and untrained recipients with both. No learning. python deepcheck.py FAMILY PREPARED [mean|P] [KEYS]"""
import dataclasses
import json
import sys

import numpy as np
import torch

from prepare import FEW, START, world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R

fam, tag, which, n = sys.argv[1], sys.argv[2], (sys.argv[3:] + ["mean"])[0], int((sys.argv[4:] + ["12"])[0])
d, j = RD.load(f"prepare_{tag}"), json.load(open(f"{RD.RUNS}/prepare_{tag}.json"))
pool, c, th = PO.Pool("practice"), F.Controller(j["width"], lr=START), d[which].cuda()
per = 8                                                                                      # seeds per step size: 32 rows with recomputation fit next to the other jobs
use = [i for i, (l, s) in enumerate(j["rows"]) if s - min(x for _, x in j["rows"]) < per]
th, lab, F.FAST["again"] = th[use], [j["rows"][i] for i in use], True
rows = len(th)
grown = [(F.Controller(w), RD.load(f"grown_{fam}_{w}")["theta"].cuda()) for w in (24, 48)]
young = [(F.Controller(w), F.Controller(w).fresh(*[("deepcheck", i) for i in range(64)])) for w in (24, 48)]
print("grown", [tuple(x[1].shape) for x in grown], "steps done", d["a"], flush=True)
who = {"trained": lambda: c.bind(th), "start": lambda: c.bind(c.fresh(*[("prepare", s) for _, s in lab])), "adamw 0.005": lambda: F.fixed(R.inverse(lr=5e-3, wd=1e-4).cuda()[None].expand(rows, -1)),
       "adamw 0.001": lambda: F.fixed(R.inverse(lr=1e-3, wd=1e-4).cuda()[None].expand(rows, -1))}
out = {}
for kind, sub in (("grown", grown), ("young", young)):
    for steps in (16, 32):
        w = dataclasses.replace(world(fam, deep=1.0), sub_steps=steps)
        q = RC.Pupils(c, th, [("deepcheck", s) for _, s in lab], w, pool, 1, sub, tag="check")
        res = {k: [] for k in who}
        for k in range(n):
            for a, f in who.items():
                with torch.no_grad():
                    res[a].append(q._improving(f(), (k,), False).cpu().numpy())
        r = {a: np.nanmean(np.array(v), 0).reshape(len(set(l for l, _ in lab)), -1) for a, v in res.items()}
        for a, v in r.items():
            diff = r["start"] - v
            out[f"{kind} {steps} {a}"] = v.round(5).tolist()
            print(kind, steps, f"{a:12s}", "ratio to unedited", v.mean(1).round(4).tolist(), "gain over the start, by step size", [f"{x.mean():+.4f}±{2.1 * x.std(ddof=1) / len(x) ** .5:.4f}" for x in diff], flush=True)
RD.save(f"deepcheck_{tag}_{which}", out)
