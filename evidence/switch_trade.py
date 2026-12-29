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

H=sum((rows(f'switch_{j}.jsonl') for j in range(24)),[])
D=draws(len(H))
out={}
for t in [0,1]:
    def vector(a):
        x=np.array([[w['out'][a]['loss'][t] for w in h['worlds']] for h in H])
        return np.c_[x[:,0],x[:,1:].mean(1)]
    z=vector('best')-vector('live')
    u,v=z.mean(0)
    rate=float(u/(u-v))
    s=z[D].mean(1)
    possible=(s[:,0]>0)&(s[:,1]<0)
    roots=s[possible,0]/(s[possible,0]-s[possible,1])
    q={str(p):float(np.mean(z@np.array([1-p,p]))) for p in [0,.01,.1,.25,.5,2/3,1]}
    out[str(16*(t+1))]=dict(crossing=rate,expected_best_minus_live=q,ordered_fraction=float(possible.mean()),
           conditional_percentiles=np.percentile(roots,[2.5,97.5]).tolist() if len(roots) else [])
out['pairs']={}
for a in ['kept','best','initial','live','cross']:
    b=np.array([[w['out'][a]['correct'] for w in h['worlds']] for h in H])
    out['pairs'][a]=dict(bothShifts=int(b[:,1:].all(1).sum()),allThree=int(b.all(1).sum()),newBreaks=int((~b[:,0]&np.array([h['worlds'][0]['out']['kept']['correct'] for h in H])).sum()))
print(json.dumps(out,indent=1))
