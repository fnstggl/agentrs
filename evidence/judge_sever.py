"""Independently recover the deployment contrasts and paired intervals."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).parent

def rows(name):
    return [json.loads(s) for s in (ROOT/name).read_text().splitlines()]

def draws(n):
    z = (83751 + np.arange(1, 10000*n+1, dtype=np.uint64)*0x6d2b79f5).astype(np.uint32)
    t = (z ^ (z >> 15)) * (z | 1)
    t ^= t + (t ^ (t >> 7)) * (t | 61)
    p = (t ^ (t >> 14)).reshape(-1, n).astype(float)/2**32
    return 2*np.floor(n*p/2).astype(int)+np.arange(n)%2

H=rows('judge_sever.jsonl')
assert [r['id'] for r in H]==list(range(4100,4196))
D=draws(96)
def summary(d):
    lo,hi=np.sort(d[D].mean(axis=1))[[249,9750]]
    return [float(d.mean()),float(lo),float(hi),float(np.median(d)),float(np.sort(d)[:-3].mean()),int((d>0).sum())]
out={}
for n in ['16','32']:
    z={name:np.array([np.mean([h[k][q][n][name] for k in ['corner','smooth'] for q in ['changed','familiar']]) for h in H]) for name in ['live','maskFit','maskSearch','maskBoth','replace']}
    a={'means':{name:float(v.mean()) for name,v in z.items()}}
    for name in z:
        a[name]=summary(z['live']-z[name])
    a['lostOrdinary']=summary(z['maskBoth']-z['replace'])
    a['fitShare']=summary((z['live']-z['maskFit']+z['maskSearch']-z['maskBoth'])/2)
    a['searchShare']=summary((z['live']-z['maskSearch']+z['maskFit']-z['maskBoth'])/2)
    out[n]=a
print(json.dumps(out,indent=1))
