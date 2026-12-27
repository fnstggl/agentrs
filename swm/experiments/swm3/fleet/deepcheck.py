"""Where does practice help an editor and where does it hurt? Trained editors, the same editors before practice and fixed rules on new editing tasks of the practised kind, separately
for recipients of every age (0, 16, 64, 256 practice steps). No learning. python deepcheck.py FAMILY PREPARED [mean|P] [TASKS]"""
import dataclasses
import json
import sys

import numpy as np
import torch

from prepare import START, world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R

fam, tag, which, n = sys.argv[1], sys.argv[2], (sys.argv[3:] + ["mean"])[0], int((sys.argv[4:] + ["6"])[0])
F.FAST.update(on=True, unroll=8)
d, j = RD.load(f"prepare_{tag}"), json.load(open(f"{RD.RUNS}/prepare_{tag}.json"))
use = [i for i, (l, s) in enumerate(j["rows"]) if s < 108]                                   # 8 seeds per step size
pool, c, th, lab = PO.Pool("practice"), F.Controller(j["width"], lr=START), d[which].cuda()[use], [j["rows"][i] for i in use]
rows, lrs = len(th), sorted({l for l, _ in lab})
G = [RD.load(f"grown_{fam}_{w}") for w in (24, 48)]
fix = lambda x: F.fixed(R.inverse(lr=x, wd=1e-4).cuda()[None].expand(rows, -1))
who = {"trained": lambda: c.bind(th), "before practice": lambda: c.bind(c.fresh(*[("prepare", s) for _, s in lab])), "adamw 0.001": lambda: fix(1e-3), "adamw 0.005": lambda: fix(5e-3)}
out = {}
for age in (0, 16, 64, 256):
    sub = [(F.Controller(int(g["width"])), g["theta"][g["age"] == age].cuda()) for g in G]
    q, res = RC.Pupils(c, th, [("deepcheck", s) for _, s in lab], world(fam, deep=1.0), pool, 1, sub, tag="check"), {k: [] for k in who}
    for k in range(n):
        for a, f in who.items():
            with torch.no_grad():
                res[a].append(q._improving(f(), (k,), False).cpu().numpy())
    r = {a: np.nanmean(np.array(v), 0).reshape(len(lrs), -1) for a, v in res.items()}
    x = r["before practice"] - r["trained"]
    out[age] = {a: v.round(5).tolist() for a, v in r.items()}
    print("age", age, {a: round(float(v.mean()), 4) for a, v in r.items() if a != "trained"}, "trained", dict(zip(lrs, r["trained"].mean(1).round(4).tolist())),
          "gain from practice", [f"{y.mean():+.4f}±{2.1 * y.std(ddof=1) / len(y) ** .5:.4f}" for y in x], flush=True)
RD.save(f"deepcheck_{tag}_{which}", out)
