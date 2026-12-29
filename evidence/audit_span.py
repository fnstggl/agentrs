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

H=sum((rows(f'span_{j}.jsonl') for j in range(24)),[])
V=rows('span_check.jsonl')
assert [h['id'] for h in H]==list(range(3100,3196))
assert [(v['id'],v['key']) for v in V]==[(i,k) for i in range(3100,3196) for k in ['corner','smooth']]

results=json.loads((ROOT/'span_results.json').read_text())
D=draws(96)
def score(d):
    lo,hi=np.sort(d[D].mean(axis=1))[[249,9750]]
    return [float(x) for x in [d.mean(),lo,hi]]
def verify(d,ref):
    np.testing.assert_allclose(score(d),[ref['mean'],ref['lo'],ref['hi']],rtol=0,atol=1e-12)
    assert ref['positive']==(ref['lo']>0 and np.delete(d,d.argmax()).mean()>0 and d[::2].mean()>0 and d[1::2].mean()>0)
out={}
for key in ['corner','smooth']:
    out[key]={}
    safe=ok=True
    for group,keys in [('related',['familiar','changed']),('misleading',['misleading']),('stable',['stable'])]:
        r=results[key][group];o=out[key][group]={}
        d={}
        for a,rep in r['report'].items():
            raw=np.array([[h['data'][key]['record'][j][a]['loss']+[h['data'][key]['record'][j][a]['cold']] for j in keys] for h in H])
            v=raw.mean(axis=1)
            np.testing.assert_allclose(v.mean(axis=0),rep['loss']+[rep['cold']])
            d[a]=dict(eight=v[:,4],cold=v[:,5],average=v[:,1:5].mean(axis=1))
            o[a]={'reached':(raw<=.01).mean(axis=(0,1)).tolist(),'median':np.median(v,axis=0).tolist()}
            if a=='original':continue
            for t in d[a]:
                m=r[a][t]
                g=d['original'][t]-d[a][t]
                verify(g,m)
                np.testing.assert_allclose([np.sort(g)[:-3].mean(),np.median(g)],[m['trim'],m['median']],rtol=0,atol=1e-12)
                assert m['wins']==int((g>1e-12).sum())
                if group=='related' and t!='average':
                    ok &= bool(m['positive'] and m['trim']>0 and m['median']>0)
                elif group!='related' and a=='full':
                    safe &= bool(m['lo']>-.005)
                o[a][t]=dict(worst_id=H[int(g.argmin())]['id'],best_id=H[int(g.argmax())]['id'],
                             min=g.min(),max=g.max(),drop_3=np.sort(g)[:-3].mean())
    assert safe==results[key]['safe'] and (ok and safe)==results[key]['passes']
out.update(checks=sum(v['count'] for v in V),max_error=max(v['max'] for v in V))
print(json.dumps(out,indent=2))
