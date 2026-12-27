"""Seconds per practice step of the batched engine, and the same work per researcher on the CPU reference. python bench.py [ordinary|deep|cpu]"""
import json
import sys
import time

import torch

from swm2.fleet import engine as F, pool as PO, recurse as RC


def run(dev, Rn, B, width=48, deep=0.0, n=4, family="short", **kw):
    p, c = PO.Pool("develop", dev), F.Controller(width, device=dev)
    th = c.fresh(*range(Rn))
    w = RC.World(family=family, B=B, deep=deep, **kw)
    q = RC.Pupils(c, th, [("bench", i) for i in range(Rn)], w, p, 16, sub=[(F.Controller(24, device=dev), F.Controller(24, device=dev).fresh(0, 1, 2))])
    q.grad(th, 0, False)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t = time.time()
    for i in range(1, n + 1):
        q.grad(th, i, False)
    if dev == "cuda":
        torch.cuda.synchronize()
    s = (time.time() - t) / n
    return dict(device=dev, researchers=Rn, problems=B, width=width, deep=deep, family=family, seconds=round(s, 4), ms_per_researcher=round(1000 * s / Rn, 3), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev == "cuda" else None)


if __name__ == "__main__":
    how = sys.argv[1]
    if how == "ordinary":
        for a in ((1, 8), (16, 16), (64, 16), (128, 16), (64, 64), (256, 16)):
            print(json.dumps(run("cuda", *a)), flush=True)
    elif how == "deep":
        for a in ((1, 8), (16, 16), (64, 16)):
            print(json.dumps(run("cuda", *a, deep=1.0, n=1)), flush=True)
    else:
        print(json.dumps(run("cpu", 1, 8, n=3)), flush=True)
        print(json.dumps(run("cpu", 1, 8, deep=1.0, n=1)), flush=True)
