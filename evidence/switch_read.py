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
assert [r['id'] for r in H]==list(range(6100,6196))
D=draws(96)
def delta(d):
    lo,hi=np.sort(d[D].mean(1))[[249,9750]]
    return dict(mean=float(d.mean()),lo=float(lo),hi=float(hi),omit=float(np.sort(d)[:-1].mean()),median=float(np.median(d)),wins=int((d>0).sum()),ok=bool(min(lo,np.sort(d)[:-1].mean(),d[::2].mean(),d[1::2].mean())>0))
out={'ms':sum(h['ms'] for h in H)}
for tag,ks in [('unchanged',[0]),('shift',[1,2]),('all',[0,1,2])]:
    group=out[tag]={}
    results={}
    for arm in ['live','kept','initial','best','cross','restored']:
        rows_=[[h['worlds'][k]['out'][arm] for k in ks] for h in H]
        v=np.array([[z['loss'] for z in row] for row in rows_]).mean(1)
        results[arm]=v
        group[arm]=dict(mean=v.mean(0).tolist(),correct=sum(z['correct'] for row in rows_ for z in row),changed=sum(z['changed'] for row in rows_ for z in row),both=sum(all(z['correct'] for z in row) for row in rows_),gap=[delta(d) for d in (v-results['live']).T])
    assert np.allclose(results['restored'],results['live'],rtol=0,atol=0)
    group['split']={k:{a:v[[h['key']==k or h['kind']==k for h in H]].mean(0).tolist() for a,v in results.items()} for k in ('corner','smooth','familiar','changed')}
out['useful']=all(g['ok'] for a in ('kept','cross') for g in out['shift'][a]['gap'])
out['safe']=all(g['lo']>-.005 for g in out['unchanged']['kept']['gap'])
out['revision']=all(g['ok'] for a in ('initial','best') for g in out['all'][a]['gap'])
print(json.dumps(out,indent=1))
