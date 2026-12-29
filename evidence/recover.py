"""Repair the bank from unrelated training draws. Refit via the worker deploy path."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import replay as r
from memory import AdaptiveMemory


def history(seed=908723, count=64, ops=8):
    rng = np.random.default_rng(seed)
    return r.BK.units(torch.tensor(np.stack([
        r.TW.shelves(rng, rng.choice(ops, 4, replace=False))[0] for _ in range(count)])))


@torch.no_grad()
def run(start, stop):
    t = time.process_time()
    g, R, y = r.twins(groups=stop)
    hist = history()
    mem = AdaptiveMemory().fit(hist)
    timed = time.process_time() - t
    for i in torch.arange(2*start, 2*stop).split(8):
        tic = time.process_time()
        b = r.bench(g, R, i)
        b.tables = mem.apply(b.tables)
        # Shared donor, independent recipient decisions. Do not share traces.
        donor = r.bench(g, R, i[::2])
        donor.tables = b.tables[::2]
        nodes = r.BK.donors(donor).repeat_interleave(2, 0)
        a, tr, s = r.BK.episode(r.fixed(), b, nodes=nodes)
        assert len(tr) == 6 and (b.sold == 6).all()
        def loss(p):
            v = -p.clamp_min(np.log(1e-4)).gather(-1, y[i,:,None]).squeeze(-1)
            mask = b.outside(b.asked)
            return (v*mask).sum(1)/mask.sum(1)
        results = {}
        for tag, h in zip(('map','pooled','always'), r.choose(s.belief,b.T)):
            results[tag] = loss(r.E.deploy(a.swapped(h),b,None,None,None,donor=False))
        results['mix'] = loss(r.BK.answers(a,b,s)[1])
        results['edit'] = ((a.change>0)&(a.change<=8*b.T)).float()
        yield dict(first=int(i[0]),prepare_s=timed,cpu_s=time.process_time()-tic,
                   **{k:v.tolist() for k,v in results.items()})


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('start',type=int)
    p.add_argument('stop',type=int)
    args=p.parse_args()
    for part in run(args.start,args.stop):
        print(json.dumps(part,allow_nan=False),flush=True)
