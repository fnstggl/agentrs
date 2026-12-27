"""Researchers of different age to practise editing on: 24 per width, kept after 0, 16, 64 and 256 practice steps under AdamW with one of three step sizes. python grow.py WIDTH FAMILY"""
import sys
import time

import torch

from prepare import world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R

if __name__ == "__main__":
    width, fam = int(sys.argv[1]), sys.argv[2]
    F.FAST["on"] = True
    c, pool, dev, t0 = F.Controller(width), PO.Pool("practice"), PO.Pool("near"), time.time()
    n, keep, age = 24, [], []
    th, Z = c.fresh(*[("grow", i) for i in range(n)]), torch.stack([R.inverse(lr=(1e-3, 3e-3, 1e-2)[i % 3], wd=1e-4) for i in range(n)]).cuda()
    keep.append(th.cpu())

    def after(s):
        if s["a"] in (16, 64, 256):
            keep.append(s["P"].cpu())
            print(width, s["a"], [round(float(x), 4) for x in RC.evaluate(c.bind(s["P"]), dev, ["common"] * n, fam, 2, 128).mean(1).reshape(-1, 3).mean(0)], round(time.time() - t0), "s", flush=True)
    RC.course(F.fixed(Z), RC.Pupils(c, th, [("grow", i) for i in range(n)], world(fam), pool, 256), 256, after=after)
    RD.keep(f"grown_{fam}_{width}", {"theta": torch.cat(keep), "age": torch.tensor([0, 16, 64, 256]).repeat_interleave(n), "width": width})
