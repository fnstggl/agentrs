"""Do lessons with the curvature of the pupil's losses (World.curved) get the signs right that first-order lessons get wrong? The same cases as slopes12.py, whose true slopes are read.
python slopes12c.py FAMILY AGE STEP [STEP ..]"""
import json
import sys
import time

import numpy as np
import torch

from prepare import START, world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R

fam, age, G = sys.argv[1], sys.argv[2], 16
T = json.load(open(f"{RD.RUNS}/slopes12_{fam}_16.json"))[age]
F.FAST.update(on=True, unroll=8)
pool, c, z0 = PO.Pool("practice"), F.Controller(24), R.inverse(lr=START, wd=1e-4).cuda()
grown = [RD.load(f"grown_{fam}_{w}") for w in (24, 48)]
base, sub = c.fresh(*[("slopecheck", i) for i in range(G)]), [(F.Controller(int(g["width"])), g["theta"][g["age"] == int(age)].cuda()) for g in grown]
n = len(T["true"])
t = lambda x: (np.reshape(x, (-1, 12)).mean(0), 2 * np.reshape(x, (-1, 12)).std(0, ddof=1) / np.sqrt(n * G))
true, way = t(T["true"]), t(T["path"])
out = {}
for step in map(float, sys.argv[3:]):
    got, t0 = {a: np.zeros((n, G, 12)) for a in (0.0, 10.0)}, time.time()
    for a in got:
        q = RC.Pupils(c, base, [("slopecheck", i) for i in range(G)], world(fam, deep=1.0, sub_steps=16, along=a, curved=step), pool, 1, sub, tag="slope")
        for k in range(n):
            x = torch.zeros(G, 12, device="cuda", requires_grad=True)
            with torch.enable_grad():
                got[a][k] = torch.autograd.grad(q._improving(F.fixed(z0 + x), (k,), True).sum(), x)[0].cpu().numpy()
            F.FAST["again"] = False
    end, along = got[0.0], (got[10.0] - got[0.0]) / 10
    out[step] = dict(end=end.tolist(), along=along.tolist())
    print(f"age {age} curved {step:g}  {(time.time() - t0) / 2 / n:.1f} s per lesson", flush=True)
    for i, m in enumerate(R.NAMES):
        print(f"  {m:9s} true end {true[0][i]:+.4f}±{true[1][i]:.4f}  lesson {t(end)[0][i]:+.4f}±{t(end)[1][i]:.4f}   | true way {way[0][i]:+.4f}±{way[1][i]:.4f}  lesson {t(along)[0][i]:+.4f}±{t(along)[1][i]:.4f}", flush=True)
    RD.save(f"slopes12c_{fam}_{age}", out)
