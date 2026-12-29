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

H=sum((rows(f'hinge_{j}.jsonl') for j in range(24)),[])
V=rows('hinge_check.jsonl')
assert [h['id'] for h in H]==[v['id'] for v in V]==list(range(2100,2196))

results=json.loads((ROOT/'hinge_results.json').read_text())
D=draws(96)
def score(d):
    lo,hi=np.sort(d[D].mean(axis=1))[[249,9750]]
    return [float(x) for x in [d.mean(),lo,hi]]
def verify(d,ref):
    np.testing.assert_allclose(score(d),[ref['mean'],ref['lo'],ref['hi']],rtol=0,atol=1e-12)
    assert ref['positive']==(ref['lo']>0 and np.delete(d,d.argmax()).mean()>0 and d[::2].mean()>0 and d[1::2].mean()>0)
out={}
for k in ['familiar','changed','shared','misleading','stable','overall']:
    keys={'shared':['familiar','changed'],'overall':['familiar','changed','misleading','stable']}.get(k,[k])
    r=results[k];out[k]={}
    d={}
    for a,row in r['report'].items():
        raw=np.array([[h['record'][j][a]['loss']+[h['record'][j][a]['cold']] for j in keys] for h in H])
        v=raw.mean(axis=1)
        np.testing.assert_allclose(v.mean(axis=0),row['loss']+[row['cold']])
        d[a]=dict(prefix=v[:,0],one=v[:,1],average=v[:,1:5].mean(axis=1),eight=v[:,4],cold=v[:,5])
        np.testing.assert_allclose(d[a]['average'].mean(),row['average'])
        out[k][a]={'reached':(raw<=.01).mean(axis=(0,1)).tolist()}
    for a,c in r['contrast'].items():
        b,t=a.split('_')
        for j,v in c.items():verify(d[t][j]-d[b][j],v)
    for a in ['full','segments','leaves','fixed']:
        g=d['original']['cold']-d[a]['cold']
        out[k][a].update(wins=int((g>1e-12).sum()),ties=int((abs(g)<=1e-12).sum()),median_gain=np.median(g),
         worst_harm=-g.min(),worst_id=H[int(g.argmin())]['id'],largest_gain=g.max(),best_id=H[int(g.argmax())]['id'])
out.update(checks=sum(v['count'] for v in V),max_error=max(v['max'] for v in V),
           knots={str(i):sum(h['size']['full']==i for h in H) for i in range(5)})
print(json.dumps(out,indent=2))
