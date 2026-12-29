"""Independently check memory transfer and acquisition costs."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).parent

def rows(name):
    return [json.loads(s) for s in (ROOT/name).read_text().splitlines()]

def draws(n):
    z = (970123 + np.arange(1, 10000*n+1, dtype=np.uint64)*0x6d2b79f5).astype(np.uint32)
    t = (z ^ (z >> 15)) * (z | 1)
    t ^= t + (t ^ (t >> 7)) * (t | 61)
    p = (t ^ (t >> 14)).reshape(-1, n).astype(float)/2**32
    return 2*np.floor(n*p/2).astype(int)+np.arange(n)%2

H=sum((rows(f'pursue_{j}.jsonl') for j in range(24)),[])
V=rows('pursue_check.jsonl')
assert [h['id'] for h in H]==[v['id'] for v in V]==list(range(300,396))
assert len({i for h in H for i in [500039+40*h['id']]+[v['i'] for v in h['past']]})==96*9
results=json.loads((ROOT/'pursue_results.json').read_text())
D=draws(96)
def score(d):
    lo,hi=np.sort(d[D].mean(axis=1))[[249,9750]]
    return [float(x) for x in [d.mean(),lo,hi]]
def verify(d,ref):
    np.testing.assert_allclose(score(d),[ref['mean'],ref['lo'],ref['hi']],rtol=0,atol=1e-12)
    assert ref['positive']==(ref['lo']>0 and np.delete(d,d.argmax()).mean()>0 and d[::2].mean()>0 and d[1::2].mean()>0)
out={}
diff={}
for k in ['linked','independent']:
    z=[h[k] for h in H]
    diff[k]={}
    for a in results[k]['recommendation']:
        n=np.array([int(a) if a.isdigit() else r['policies'][a] for r in z])
        e=np.array([r['out']['mix']['loss'][i] for r,i in zip(z,n)])
        b=np.array([r['out']['mix']['refits'][i] for r,i in zip(z,n)])
        diff[k][a]=dict(count=n,risk=e,refit=b,utility=e+.01*n)
    L={a:np.array([v['out'][a]['loss'][:3] for v in z]).mean(axis=1) for a in z[0]['out']}
    for a in L:
        verify(L[a]-L['mix'],results[k]['diff'][a])
    # How much would an ideal stopping rule with access to the query grades save?
    # Descriptive only, not available to any agent.
    cost=np.stack([diff[k][str(i)]['utility'] for i in range(5)])
    stop=diff[k]['tree']['count']
    best=cost.argmin(axis=0)
    out[k]={'stop_hist':np.bincount(stop,minlength=5).tolist(),
       'retrospective_best':float(cost.min(axis=0).mean()),
       'stopped_before_best':int((stop<best).sum()),'after_best':int((stop>best).sum()),
       'regret':float(np.mean(diff[k]['tree']['utility']-cost.min(axis=0))),
       'early_harm_gt_price':int(((stop<4)&(diff[k]['tree']['risk']-cost[4]+.04>.01)).sum())}
diff['overall']={a:{q:(diff['linked'][a][q]+diff['independent'][a][q])/2 for q in r}
                 for a,r in diff['linked'].items()}
for k,A in diff.items():
    for a,B in A.items():
        if a!='tree':
            for q,x in B.items():
                verify(x-A['tree'][q],results[k]['delta'][a][q])
out['checks']=sum(v['tests'] for v in V)
out['max_error']=max(v['max'] for v in V)
out['uses_general']=[sum(h['summary']['prob']>.5 for h in H[j::2]) for j in [0,1]]
print(json.dumps(out,indent=2))
