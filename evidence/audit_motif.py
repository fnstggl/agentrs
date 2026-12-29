"""Independently check memory transfer and acquisition costs."""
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

H=sum((rows(f'motif_{j}.jsonl') for j in range(24)),[])
V=rows('motif_check.jsonl')
assert [h['id'] for h in H]==[v['id'] for v in V]==list(range(1100,1196))

results=json.loads((ROOT/'motif_results.json').read_text())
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
    r=results[k]
    d={};rates={}
    for a,row in r['report'].items():
        def collect(f):
            return np.array([[f(h['record'][j]['arms'][a]) for j in keys] for h in H])
        x=collect(lambda v:v['loss'])
        np.testing.assert_allclose(x.mean(axis=(0,1)),row['loss'])
        np.testing.assert_allclose((x.mean(1)<=.01).mean(axis=0),row['reached'])
        rates[a]=(x<=.01).mean(axis=(0,1)).tolist()
        d[a]=dict(curve=x[:,:,1:].mean((1,2)),early=x[:,:,1:3].mean((1,2)),
                  last=x[:,:,-1].mean(1),cold=collect(lambda v:v['cold']).mean(1))
    for a,c in r['contrast'].items():
        b,t=('old','same') if a=='fixed' else (a,'learn')
        for j,v in c.items():verify(d[b][j]-d[t][j],v)
    g=d['old']['curve']-d['learn']['curve']
    out[k]=dict(individual_rates=rates,median=float(np.median(g)),wins=int((g>0).sum()),largest_harm=float(-g.min()),
        largest_loss_id=H[int(g.argmin())]['id'],worst_loss_ids=[H[i]['id'] for i in np.argsort(g)[:4]],
        earliest=next((j for j,v in enumerate(r['report']['learn']['loss']) if v<r['report']['learn']['loss'][0]),None))
out.update(checks=sum(v['count'] for v in V),max_error=max(v['max'] for v in V))
print(json.dumps(out,indent=2))
