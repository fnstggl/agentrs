"""Independently check memory transfer and acquisition costs."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).parent

def rows(name):
    return [json.loads(s) for s in (ROOT/name).read_text().splitlines()]

def draws(n):
    z = (346901 + np.arange(1, 10000*n+1, dtype=np.uint64)*0x6d2b79f5).astype(np.uint32)
    t = (z ^ (z >> 15)) * (z | 1)
    t ^= t + (t ^ (t >> 7)) * (t | 61)
    p = (t ^ (t >> 14)).reshape(-1, n).astype(float)/2**32
    return 2*np.floor(n*p/2).astype(int)+np.arange(n)%2

H=sum((rows(f'challenge_{j}.jsonl') for j in range(24)),[])
V=rows('challenge_check.jsonl')
assert [h['id'] for h in H]==[v['id'] for v in V]==list(range(1100,1196))

results=json.loads((ROOT/'challenge_results.json').read_text())
D=draws(96)
def score(d):
    lo,hi=np.sort(d[D].mean(axis=1))[[249,9750]]
    return [float(x) for x in [d.mean(),lo,hi]]
def verify(d,ref):
    np.testing.assert_allclose(score(d),[ref['mean'],ref['lo'],ref['hi']],rtol=0,atol=1e-12)
    assert ref['positive']==(ref['lo']>0 and np.delete(d,d.argmax()).mean()>0 and d[::2].mean()>0 and d[1::2].mean()>0)
out={}
for k in ['steady','changed','overall']:
    keys=['steady','changed'] if k=='overall' else [k]
    z=results[k]
    d={}
    out[k]={}
    for a in z['report']:
        def vals(f):
            return np.array([[f(h[b]['record'][a],h[b]) for b in keys] for h in H]).mean(1)
        x=vals(lambda v,s:np.mean([v['cases'][n]['loss'][2:] for n in ['middle','deep']],axis=0))
        np.testing.assert_allclose(x.mean(0),z['report'][a]['loss'][2:])
        d[a]=dict(two=x[:,0],last=x[:,-1],cold=vals(lambda v,s:np.mean([v['cases'][n]['cold'] for n in ['middle','deep']])),
                 stable=vals(lambda v,s:v['cases']['stable']['loss'][-1]),exact=vals(lambda v,s:v['tree']==s['hidden']))
    for a,c in z['contrast'].items():
        for j,r in c.items():
            sign=-1 if j=='exact' else 1
            verify((d[a][j]-d['active'][j])*sign,r)
    old=d['keep']['exact']==0
    for a,x in d.items():
        out[k][a]=dict(among_wrong=float(x['last'][old].mean()) if old.any() else None,
                       losses_over_01=int((x['last']-d['keep']['last']>.01).sum()),
                       largest_loss=float((x['last']-d['keep']['last']).max()),
                       better_than_keep=int((x['last']<d['keep']['last']).sum()))
    for a in ['active','random']:
        hist=[h[b]['record'][a] for h in H for b in keys]
        changes=[h[b]['record'][a]['tree']!=h[b]['record']['robust']['tree'] for h in H for b in keys]
        counts=np.array([len(v['trace']) for v in hist])
        out[k][a].update(counts=np.bincount(counts,minlength=3).tolist(),changes=sum(changes))
        np.testing.assert_allclose(counts.mean(),z['report'][a]['buys'])
        wins=d['robust']['last']-d[a]['last']
        out[k][a].update(gains_over_01=int((wins>.01).sum()),losses_over_robust=int((wins<-.01).sum()))
past=sum((rows(f'history_{j}.jsonl') for j in range(24)),[])
assert [v['id'] for v in past]==list(range(1100,1196))
assert len({v['i'] for h in past for v in h['past']})==768
out.update(source_ms=sum(v['ms'] for v in past))
out.update(checks=sum(v['count'] for v in V),max_error=max(v['max'] for v in V))
print(json.dumps(out,indent=2))
