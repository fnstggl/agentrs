"""Independently check memory transfer and acquisition costs."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).parent

def rows(name):
    return [json.loads(s) for s in (ROOT/name).read_text().splitlines()]

def draws(n):
    z = (331127 + np.arange(1, 10000*n+1, dtype=np.uint64)*0x6d2b79f5).astype(np.uint32)
    t = (z ^ (z >> 15)) * (z | 1)
    t ^= t + (t ^ (t >> 7)) * (t | 61)
    p = (t ^ (t >> 14)).reshape(-1, n).astype(float)/2**32
    return np.floor(n*p).astype(int)

H=sum((rows(f'decide_{j}.jsonl') for j in range(24)),[])
V=rows('decide_check.jsonl')
assert [h['id'] for h in H]==[v['id'] for v in V]==list(range(300,396))
assert len({i for h in H for i in [h['target']]+[v['i'] for v in h['past']]})==96*9
results=json.loads((ROOT/'decide_results.json').read_text())
D=draws(96)
def score(d):
    lo,hi=np.quantile(d[D].mean(axis=1),[.025,.975])
    return [float(x) for x in [d.mean(),lo,hi]]
def verify(d,ref):
    np.testing.assert_allclose(score(d),[ref['mean'],ref['lo'],ref['hi']],rtol=0,atol=1e-12)
    assert ref['positive']==(ref['lo']>0 and np.delete(d,d.argmax()).mean()>0)
out={}
mix={}
for k in ['linked','independent']:
    names=results['report'][k]
    c={a:np.array([r[k]['out'][a]['loss']+[r[k]['out'][a]['common']] for r in H]) for a in names}
    e={a:x[:,:3].mean(1) for a,x in c.items()}
    later={a:x[:,1:5].mean(1) for a,x in c.items()}
    for a in names:
        mix[a]=mix.get(a,0)+later[a]/2
        np.testing.assert_allclose(names[a]['means'],c[a].mean(0),atol=1e-12,rtol=0)
        if a!='full':
            for u,v in zip([e,later,{b:x[:,4] for b,x in c.items()},{b:x[:,5] for b,x in c.items()}],
                           results['compare'][a][k], strict=True):
                verify(u[a]-u['full'],v)
    out[k]=dict(delay_counts={a:np.array([r['stats'][k][a] for r in V]).sum(0).tolist() for a in names},
                empty_minus_all_early=score(e['empty']-e['all']),
                empty_minus_fixed_early=score(e['empty']-e['fixed']),
                empty_minus_test_early=score(e['empty']-e['test']),
                empty_minus_test_late=score(later['empty']-later['test']),
                test_minus_empty_end=[score(c['test'][:,j]-c['empty'][:,j]) for j in [4,5]])
for a,v in results['compare'].items():
    verify(mix[a]-mix['full'],v['both'])
out['mixture']={a:float(x.mean()) for a,x in mix.items()}
out['max_error']=max(r['max'] for r in V)
out['checks']=sum(r['tests'] for r in V)
out['same_first']=sum(r['same'] for r in V)
print(json.dumps(out,indent=2))
