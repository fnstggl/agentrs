"""Post-hoc robustness. Never prefer the old terminal contact on recipients.
Compare removal of the fragment while preserving the same ranking rule."""
from .practice import load,read
from .study import deploy
from .infer import Generator
from interlock.host import Device,offers
from lab.interlock import scores
from random import Random
import json,time
import numpy as np

def score(g,data):
    ids=np.arange(len(g.items))
    x,y=zip(*data)
    err,heads=scores(g.simulate(ids,x),y)
    elig=ids[err==err.min()]
    rng=Random(857)
    U=[[rng.randrange(64) for _ in range(12)] for _ in range(128)]
    v=np.take_along_axis(heads[elig],g.simulate(elig,U),axis=1)
    i=elig[((v-v.mean(0))**2).sum(1).argmin()]
    return g.raw(i),[len(elig),len(ids)*8+v.size]

def run(h):
    start=time.process_time()
    g=Generator(load(h))
    for r in map(json.loads,open('interlock/rows.jsonl')):
        if r['group']!=h:continue
        host=Device(h,r['kind'],r['side'],True)
        data=[(x,host.answer(x)) for x in offers(r['tape'],50)[::4]]
        raw,w=score(g,data)
        result=deploy({'neutral':raw},data,host)
        print(json.dumps(dict(h=h,k=r['kind'],s=r['side'],work=w,output=result)),flush=True)

if __name__=='__main__':
    for h in range(20,28):run(h)
