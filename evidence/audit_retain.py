"""Independently recover the deployment contrasts and paired intervals."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).parent

def rows(name):
    return [json.loads(s) for s in (ROOT/name).read_text().splitlines()]

def draws(n):
    z = (331705 + np.arange(1, 10000*n+1, dtype=np.uint64)*0x6d2b79f5).astype(np.uint32)
    t = (z ^ (z >> 15)) * (z | 1)
    t ^= t + (t ^ (t >> 7)) * (t | 61)
    p = (t ^ (t >> 14)).reshape(-1, n).astype(float)/2**32
    return 2*np.floor(n*p/2).astype(int)+np.arange(n)%2

H=sum((rows(f'retain_{j}.jsonl') for j in range(24)),[])
V=rows('retain_check.jsonl')
assert [h['id'] for h in H]==[v['id'] for v in V]==list(range(1100,1196))

results=json.loads((ROOT/'retain_results.json').read_text())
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
    for i,name in enumerate(['one','two','four','eight','cold']):
        def value(a):
            def one(v):
                if a=='prefix':return v['no']
                src=a if a in ('old','early','grid') else 'learn'
                t=v['arms'][src]['stages'][min(i,3)]
                return t['cold' if i==4 else 'loss']['joint' if src!='learn' else a]
            return np.array([[one(h['record'][j]) for j in keys] for h in H])
        d={a:value(a) for a in r['report'][name]}
        for a,v in d.items():
            np.testing.assert_allclose(v.mean(),r['report'][name][a])
            if a!='joint':verify((v-d['joint']).mean(1),r['contrast'][name][a])
        g=(d['prefix']-d['joint']).mean(1)
        m=(d['map']-d['joint']).mean(1)
        sizes=[len(h['record'][j]['arms']['learn']['stages'][min(i,3)]['list']) for h in H for j in keys]
        out[k][name]=dict(mean_size=np.mean(sizes),max_size=max(sizes),wins_vs_prefix=int((g>0).sum()),wins_vs_map=int((m>0).sum()),
                            rates={a:float((v<=.01).mean()) for a,v in d.items()},median_gain=np.median(g),
                            worst_harm=-g.min(),worst_id=H[int(g.argmin())]['id'])
out.update(checks=sum(v['count'] for v in V),max_error=max(v['max'] for v in V))
print(json.dumps(out,indent=2))
