"""slopecheck.py for all twelve numbers of an editing rule. Per number and age of the recipient: the true slope of the loss after the edit and of the mean loss along the edit (paired
central differences, +-0.2 in the number), and what the two lessons of an editor say about it. If "along" agrees with the truth along the way but not with the truth at the end, the
lesson is right and its goal is wrong. python slopes12.py FAMILY [TASKS] [AGES] [STEPS]"""
import sys

import numpy as np
import torch

from prepare import START, world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R

fam, n, ages, steps = sys.argv[1], int((sys.argv[2:] + ["4"])[0]), [int(x) for x in (sys.argv[3:] + ["0,256"])[0].split(",")], int((sys.argv[4:] + ["16"])[0])
G, D = 16, 0.2
F.FAST.update(on=True, unroll=8)
pool, c, z0, way = PO.Pool("practice"), F.Controller(24), R.inverse(lr=START, wd=1e-4).cuda(), []
grown = [RD.load(f"grown_{fam}_{w}") for w in (24, 48)]
base, real = c.fresh(*[("slopecheck", i) for i in range(G)]), RC.Pupils.grad


def grad(self, P, t, graph, which=0):
    l, g = real(self, P, t, graph, which)
    way.append(l.detach())
    return l, g


RC.Pupils.grad = grad
out = {}
for age in ages:
    sub = [(F.Controller(int(g["width"])), g["theta"][g["age"] == age].cuda()) for g in grown]
    q = {a: RC.Pupils(c, base, [("slopecheck", i) for i in range(G)], world(fam, deep=1.0, sub_steps=steps, along=a), pool, 1, sub, tag="slope") for a in (0.0, 10.0)}
    true, path, end, both = np.zeros((n, G, 12)), np.zeros((n, G, 12)), np.zeros((n, G, 12)), np.zeros((n, G, 12))
    for k in range(n):
        for i in range(12):
            r = []
            for s in (1, -1):
                z = z0.clone()
                z[i] += s * D
                way.clear()
                with torch.no_grad():
                    r.append((q[0.0]._improving(F.fixed(z.expand(G, -1)), (k,), False), torch.stack(way[1:steps]).mean(0)))
            true[k, :, i], path[k, :, i] = [((a - b) / (2 * D)).cpu().numpy() for a, b in zip(*r)]
        for a, to in ((0.0, end), (10.0, both)):
            x = torch.zeros(G, 12, device="cuda", requires_grad=True)
            with torch.enable_grad():
                to[k] = torch.autograd.grad(q[a]._improving(F.fixed(z0 + x), (k,), True).sum(), x)[0].cpu().numpy()
            F.FAST["again"] = False
    t = lambda x: (x.reshape(-1, 12).mean(0), 2 * x.reshape(-1, 12).std(0, ddof=1) / np.sqrt(n * G))
    out[age] = dict(true=true.tolist(), path=path.tolist(), end=end.tolist(), along=((both - end) / 10).tolist())
    RD.save(f"slopes12_{fam}_{steps}", out)
    for i, name in enumerate(R.NAMES):
        print(f"age {age:3d} {name:9s}" + "  ".join(f"{w} {t(x)[0][i]:+.4f}±{t(x)[1][i]:.4f}" for w, x in (("true end", true), ("true way", path), ("| lesson end", end), ("lesson way", (both - end) / 10))), flush=True)
