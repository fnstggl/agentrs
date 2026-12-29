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

J=sum((rows(f'joint_{j}.jsonl') for j in range(24)),[])
assert [h['id'] for h in J]==list(range(8100,8196))
D=draws(len(J))
def delta(d):
    lo,hi=np.sort(d[D].mean(1))[[249,9750]]
    return dict(mean=float(d.mean()),lo=float(lo),hi=float(hi),omit=float(np.sort(d)[:-1].mean()),median=float(np.median(d)),wins=int((d>0).sum()),ok=bool(min(lo,np.sort(d)[:-1].mean(),d[::2].mean(),d[1::2].mean())>0))

C=sum((rows(f'jointctrl_{j}.jsonl') for j in range(24)),[])
assert [h['id'] for h in J]==[h['id'] for h in C]
out={}
for k in ['early','fixed']:
    out[k]=z={}
    pairs=[(r,c[k]) for h,history in zip(J,C) for r,c in zip(h['results'],history['out'])]
    assert len(pairs)==288
    for r,c in pairs:
        if c['j']==r['choice']['joint']:
            assert c['loss']==[r['losses'][t]['joint'] for t in ['24','32']]
    z['different']=sum(r['choice']['joint']!=c['j'] for r,c in pairs)
    z['correct']=sum(r['truth']==c['j'] for r,c in pairs)
    a=np.array([c['loss'] for r,c in pairs]).reshape(96,3,2).mean(1)
    b=np.array([[r['losses'][t]['joint'] for t in ['24','32']] for r,c in pairs]).reshape(96,3,2).mean(1)
    z['mean']=a.mean(0).tolist()
    z['minus_joint']=[delta(d) for d in (a-b).T]
    z['ids_with_changes']=[h['id'] for h,history in zip(J,C) if any(c[k]['j']!=r['choice']['joint'] for c,r in zip(history['out'],h['results']))]
print(json.dumps(out,indent=1))
