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

L=rows('adapt_trace.jsonl')
assert [(r['id'],r['key']) for r in L]==[(i,k) for i in range(5100,5196) for k in ('corner','smooth')]
D=draws(96)
def delta(d):
    lo,hi=np.sort(d[D].mean(1))[[249,9750]]
    return [float(v) for v in (d.mean(),lo,hi,np.sort(d)[:-1].mean())]
result={}
for tag,ks in [('all',['familiar','changed','misleading','stable']),('related',['familiar','changed'])]:
    t=np.array([[r['cases'][k] for k in ks] for r in L]).mean(1)
    h=t.reshape((96,2,2)).mean(1)
    a,b=h.T
    wrong=np.array([not r['same'] for r in L])
    ids=np.argsort(-a)[:5]
    result[tag]=dict(wrong=int(wrong.sum()),original=float(a.mean()),corrected=float(b.mean()),gain=delta(a-b),top=[int(j+5100) for j in ids],
                     share=float(a[ids].sum()/a.sum()),wrongShare=float(t[wrong,0].sum()/a.sum()/2))
s={n:np.array([r['stableExactGraphNoEdit'][n] for r in L]).reshape((96,2)).mean(1) for n in ('own','exactSmooth','exactSwitch','exactBoth')}
result['stable']={n:{'mean':float(v.mean()),'benefit':delta(s['own']-v)} for n,v in s.items()}
print(json.dumps(result,indent=1))
