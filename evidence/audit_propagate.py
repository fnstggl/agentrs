"""Independently check memory transfer and acquisition costs."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).parent

def rows(name):
    return [json.loads(s) for s in (ROOT/name).read_text().splitlines()]

def draws(n):
    z = (309745 + np.arange(1, 10000*n+1, dtype=np.uint64)*0x6d2b79f5).astype(np.uint32)
    t = (z ^ (z >> 15)) * (z | 1)
    t ^= t + (t ^ (t >> 7)) * (t | 61)
    p = (t ^ (t >> 14)).reshape(-1, n).astype(float)/2**32
    return 2*np.floor(n*p/2).astype(int)+np.arange(n)%2

H=sum((rows(f'propagate_{j}.jsonl') for j in range(24)),[])
V=rows('propagate_check.jsonl')
assert [h['id'] for h in H]==[v['id'] for v in V]==list(range(900,996))
assert len({i for h in H for i in [500039+40*h['id']]+[v['i'] for v in h['past']]})==96*9
results=json.loads((ROOT/'propagate_results.json').read_text())
D=draws(96)
def score(d):
    lo,hi=np.sort(d[D].mean(axis=1))[[249,9750]]
    return [float(x) for x in [d.mean(),lo,hi]]
def verify(d,ref):
    np.testing.assert_allclose(score(d),[ref['mean'],ref['lo'],ref['hi']],rtol=0,atol=1e-12)
    assert ref['positive']==(ref['lo']>0 and np.delete(d,d.argmax()).mean()>0 and d[::2].mean()>0 and d[1::2].mean()>0)
out={}
for k,keys in [('linked',['linked']),('shifted',['shifted']),('overall',['linked','shifted'])]:
    def mean(f):
        a=np.array([[f(h[q]['arms']) for q in keys] for h in H])
        return a.mean(axis=1)
    contrasts=results[k]['contrast']
    arms={}
    out[k]={}
    for a,r in results[k]['rec'].items():
        x=mean(lambda z:z[a]['loss'])
        d=dict(curve=x.mean(axis=1),early=x[:,:3].mean(axis=1),final=x[:,4],
               cold=mean(lambda z:z[a]['refits'][4]))
        for j,p in d.items():
            np.testing.assert_allclose(r[j],p.mean(),rtol=0,atol=1e-12)
        arms[a]=d
        trees=mean(lambda z:[int(t!=u) for t,u in zip(z[a]['trees'],z['point']['trees'])])
        buys=mean(lambda z:[int(t[0]!=u[0]) for t,u in zip(z[a]['trace'],z['point']['trace'])])
        out[k][a]={'trajectory':x.mean(axis=0).tolist(),'tree_changes':float(trees.sum()*len(keys)),
            'purchase_changes':float(buys.sum()*len(keys)),
            'perfect_clock':sum(v['stats'][q][a][-1] for v in V for q in keys)}
    pairs={a:(a,'joint') for a in ['point','soft','turn','eight','full']}
    pairs.update(fixed=('point','fixed'),eightFull=('full','eight'),scaleFull=('full','scale'),eightScale=('scale','eight'))
    for a,(b,c) in pairs.items():
        for j,r in contrasts[a].items():
            verify(arms[b][j]-arms[c][j],r)
    for a in ['eight','scale']:
        excess=arms[a]['curve']-arms['full']['curve']
        out[k][a]['excess_over_01']=int((excess>.01).sum())
        out[k][a]['largest_excess']=float(excess.max())
        out[k][a]['median_excess']=float(np.median(excess))
        out[k][a]['largest_ids']=[H[j]['id'] for j in np.argsort(excess)[::-1][:4]]
    d=arms['point']['curve']-arms['joint']['curve']
    out[k]['joint']['top_benefits']=sorted(d.tolist())[-4:]
    out[k]['joint']['top_harms']=sorted(d.tolist())[:4]
out['checks']=sum(v['tests'] for v in V)
out['max_error']=max(v['max'] for v in V)
print(json.dumps(out,indent=2))
