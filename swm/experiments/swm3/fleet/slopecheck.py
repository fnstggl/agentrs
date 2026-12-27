"""Does the learning signal of an editor point the right way? One number is varied, the log step size of a fixed rule that edits recipients of one age. True slope: paired central
difference of the very objective that is practised (same recipients, problems and minibatches). Signal: the derivative that practice uses, split into its part from the end of the
edit and its part from the losses along the edit (first order: the pupil's later gradients count as fixed). Evaluation only, nothing is learned.
python slopecheck.py FAMILY [TASKS]"""
import sys

import numpy as np
import torch

from prepare import world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R

fam, n, G, D = sys.argv[1], int((sys.argv[2:] + ["4"])[0]), 16, 0.35
F.FAST.update(on=True, unroll=8)
pool, c = PO.Pool("practice"), F.Controller(24)
grown = [RD.load(f"grown_{fam}_{w}") for w in (24, 48)]
rule = lambda x: R.inverse(lr=x, wd=1e-4).cuda()
out = {}


def ci(x):
    x = np.asarray(x).reshape(-1)
    return f"{x.mean():+.4f}±{2 * x.std(ddof=1) / len(x) ** .5:.4f}"


for steps in (16, 32):
    for lr in (1.5e-3, 5e-3):
        z0, dz = rule(lr), rule(lr * np.e) - rule(lr)
        assert torch.allclose(rule(lr * np.exp(D)), z0 + D * dz, atol=1e-4)                  # the code is linear in the log step size
        for age in (0, 16, 64, 256):
            sub = [(F.Controller(int(g["width"])), g["theta"][g["age"] == age].cuda()) for g in grown]
            base = c.fresh(*[("slopecheck", i) for i in range(G)])
            q = {a: RC.Pupils(c, base, [("slopecheck", i) for i in range(G)], world(fam, deep=1.0, sub_steps=steps, along=a), pool, 1, sub, tag="slope") for a in (0.0, 10.0)}
            true, end, both = [], [], []
            for k in range(n):
                with torch.no_grad():
                    up, down = (q[0.0]._improving(F.fixed((z0 + s * D * dz).expand(G, -1)), (k,), False) for s in (1, -1))
                true.append(((up - down) / (2 * D)).cpu().numpy())
                for a, to in ((0.0, end), (10.0, both)):
                    x = torch.zeros(G, 1, device="cuda", requires_grad=True)
                    with torch.enable_grad():
                        r = q[a]._improving(F.fixed(z0 + x * dz), (k,), True)
                        to.append(torch.autograd.grad(r.sum(), x)[0][:, 0].cpu().numpy())
                    F.FAST["again"] = False
            true, end, both = map(np.array, (true, end, both))
            out[f"{steps} {lr} {age}"] = dict(true=true.tolist(), end=end.tolist(), along=((both - end) / 10).tolist())
            print(f"{steps} steps, step size {lr:g}, age {age:3d}: true slope {ci(true)}  signal end {ci(end)}  along x10 {ci(both - end)}  together {ci(both)}", flush=True)
            RD.save(f"slopecheck_{fam}", out)
