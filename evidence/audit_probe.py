"""Independently check memory transfer and acquisition costs."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).parent

def rows(name):
    return [json.loads(s) for s in (ROOT/name).read_text().splitlines()]

def draws(n):
    z = (875201 + np.arange(1, 10000*n+1, dtype=np.uint64)*0x6d2b79f5).astype(np.uint32)
    t = (z ^ (z >> 15)) * (z | 1)
    t ^= t + (t ^ (t >> 7)) * (t | 61)
    p = (t ^ (t >> 14)).reshape(-1, n).astype(float)/2**32
    return 2*np.floor(n*p/2).astype(int)+np.arange(n)%2

H=sum((rows(f'probe_{j}.jsonl') for j in range(24)),[])
V=rows('probe_check.jsonl')
assert [h['id'] for h in H]==[v['id'] for v in V]==list(range(700,796))
assert len({i for h in H for i in [500039+40*h['id']]+[v['i'] for v in h['past']]})==96*9
results=json.loads((ROOT/'probe_results.json').read_text())
D=draws(96)
def score(d):
    lo,hi=np.sort(d[D].mean(axis=1))[[249,9750]]
    return [float(x) for x in [d.mean(),lo,hi]]
def verify(d,ref):
    np.testing.assert_allclose(score(d),[ref['mean'],ref['lo'],ref['hi']],rtol=0,atol=1e-12)
    assert ref['positive']==(ref['lo']>0 and np.delete(d,d.argmax()).mean()>0 and d[::2].mean()>0 and d[1::2].mean()>0)
out={}
for k in ['linked','shifted']:
    contrasts=results[k]['contrast']
    arms={}
    for a,r in results[k]['rec'].items():
        v=[h[k]['arms'][a] for h in H]
        x=np.array([b['loss'] for b in v])
        d=dict(curve=x.mean(axis=1),early=x[:,:3].mean(axis=1),final=x[:,4],
               cold=np.array([b['refits'][4] for b in v]),component=np.array([b['component'] for b in v]))
        for j,p in d.items():
            np.testing.assert_allclose(r[j],p.mean(),rtol=0,atol=1e-12)
        arms[a]=d
    for n,q in contrasts.items():
        for b,z in q['tests'].items():
            for j,r in z.items():
                verify(arms[b][j]-arms['adapt'+n][j],r)
        for j,r in q['same'].items():
            verify(arms['scale'+n][j]-arms['same'+n][j],r)
    out[k]={}
    for n in ['5','8']:
        a=arms['adapt'+n]
        odds=np.array([h[k]['probes']['adapt'][int(n)-1][3] for h in H])
        delta=a['curve']-arms['full']['curve']
        worst=np.argsort(delta)[::-1][:5]
        out[k][n]={'fallback':int((odds>.5).sum()),'worst_ids':[H[i]['id'] for i in worst],
            'total_excess':float(delta.sum()),'top5_excess':float(delta[worst].sum()),
            'worse_by_over_price':int((delta>.01).sum()),
            'perfect_clock':int(sum(v['stats'][k]['adapt'+n][-1] for v in V)),
            'unique_sequences':len(set(tuple(t[0] for t in h[k]['probes']['adapt'][:int(n)]) for h in H)),
            'same_history_different_plan':sum([t[0] for t in h['linked']['probes']['adapt'][:int(n)]]!=
                 [t[0] for t in h['shifted']['probes']['adapt'][:int(n)]] for h in H)}
out['checks']=sum(v['tests'] for v in V)
out['max_error']=max(v['max'] for v in V)
print(json.dumps(out,indent=2))
