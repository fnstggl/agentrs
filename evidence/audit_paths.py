"""Independently check memory transfer and acquisition costs."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).parent

def rows(name):
    return [json.loads(s) for s in (ROOT/name).read_text().splitlines()]

def draws(n):
    z = (330937 + np.arange(1, 10000*n+1, dtype=np.uint64)*0x6d2b79f5).astype(np.uint32)
    t = (z ^ (z >> 15)) * (z | 1)
    t ^= t + (t ^ (t >> 7)) * (t | 61)
    p = (t ^ (t >> 14)).reshape(-1, n).astype(float)/2**32
    return np.floor(n*p).astype(int)

H=sum((rows(f'path_{j}.jsonl') for j in range(24)),[])
V=rows('path_check.jsonl')
assert [h['id'] for h in H]==[v['id'] for v in V]==list(range(100,196))
assert len({i for h in H for i in [h['target']]+[v['i'] for v in h['past']]})==96*9
results=json.loads((ROOT/'path_results.json').read_text())
D=draws(96)
def score(d):
    lo,hi=np.quantile(d[D].mean(axis=1),[.025,.975])
    return [float(x) for x in [d.mean(),lo,hi]]
def verify(d,ref):
    np.testing.assert_allclose(score(d),[ref['mean'],ref['lo'],ref['hi']],rtol=0,atol=1e-12)
    assert ref['positive']==(ref['lo']>0 and np.delete(d,d.argmax()).mean()>0)
out={}
effects={}
for k in ['linked','independent']:
    p=results[k]
    c={a:np.array([r[k]['out'][a]['loss']+[r[k]['out'][a]['common']] for r in H]) for a in p['report']}
    e={a:x[:,:3].mean(1) for a,x in c.items()}
    effects[k]=e['empty']-e['all']
    for a,obj in p['delta'].items():
        verify(e[a]-e['all'],obj['early'])
        for j,v in enumerate(obj['curve']):
            verify(c[a][:,j]-c['all'][:,j],v)
    verify(e['empty']-e['fixed'],p['fixed'])
    verify(c['empty'][:,2]-c['all'][:,1],p['less'])
    out[k]={a:np.array([r['stats'][k][a] for r in V]).sum(0).tolist() for a in c}
out['linked_minus_independent']=score(effects['linked']-effects['independent'])
out['max_error']=max(r['max'] for r in V)
out['checks']=sum(r['tests'] for r in V)
out['same_first']=sum(r['same'] for r in V)
print(json.dumps(out,indent=2))
