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

H=sum((rows(f'adapt_{j}.jsonl') for j in range(24)),[])
assert [r['id'] for r in H]==list(range(5100,5196))
kinds=['familiar','changed','misleading','stable']
keys=['corner','smooth']
times=['early','late','repeat']
R=json.loads((ROOT/'adapt_results.json').read_text())
D=draws(len(H))
def summary(d,ref=None):
    lo,hi=np.sort(d[D].mean(axis=1))[[249,9750]]
    ok=bool(min(lo,np.delete(d,d.argmax()).mean(),d[::2].mean(),d[1::2].mean())>0)
    if ref is not None:
        np.testing.assert_allclose([d.mean(),lo,hi],[ref['mean'],ref['lo'],ref['hi']],rtol=0,atol=1e-12)
        assert ok==ref['positive']
    return dict(mean=float(d.mean()),lo=float(lo),hi=float(hi),median=float(np.median(d)),trim=float(np.sort(d)[:-3].mean()),wins=int((d>0).sum()),passed=ok)
out={}
checked=0
for g in ('related','corner','smooth','stable','misleading'):
    arms=R[g]['early'].keys()
    ks=[g] if g in keys else keys
    qq=[g] if g in kinds else kinds[:2]
    group=out[g]={}
    scores={}
    for t in times:
        v=group[t]={}
        a=scores[t]={}
        for arm in arms:
            x=np.array([[[h['data'][k]['record'][q]['loss'][t][arm] for q in qq] for k in ks] for h in H])
            a[arm]=x.mean((1,2))
            assert abs(x.mean()-R[g][t][arm]['mean'])<1e-12
            v[arm]={'reached':float((x<=.01).mean()),'loss':float(x.mean())}
        for arm in arms:
            v[arm]['vs']=summary(a[arm]-a['active_robust' if arm.startswith('active_') else 'robust'],R[g][t][arm]['gap'])
            checked+=1
    e,l,r=[scores[t] for t in times]
    group['newVsReplay']=summary(r['robust']-l['robust'],R[g]['newVsReplay'])
    group['growth']=summary(e['robust']-l['robust']-e['plain']+l['plain'],R[g]['growth'])
    group['direct']=summary(l['active_robust']-l['robust'],R[g]['direct'])
    group['newVsEarly']=summary(e['robust']-l['robust'])
    group['less']=summary(l['plain']-e['robust'])
    checked+=3
pos=lambda group,t,arm:out[group][t][arm]['vs']['passed']
safe=all(out[g][t]['plain']['vs']['lo']>-.005 for g in ('stable','misleading') for t in times[:2])
transfer=safe and all(pos('related',t,a) for a in ('plain','trim','full','original') for t in times[:2]) and all(out[k]['late']['plain']['vs']['mean']>0 for k in keys)
active=all(pos('related',t,a) for a in ('active_plain','active_trim') for t in times[:2])
growth=all(out['related'][q]['passed'] for q in ('newVsReplay','growth'))
assert (safe,transfer,active,growth)==tuple(R[k] for k in ['protectedGroups','transfer','activeRepair','growth'])
work=0
for h in H:
    for k in keys:
        for rec in h['data'][k]['record'].values():
            for t,n in zip(times,[16,32,32]):
                for (best,ids),d in zip(rec['roster'],rec['diag'][t]):
                    assert best in ids and ids[0]==0 and len(set(ids))==len(ids)
                    expected=(1+10*(len(ids)-1))*(1+n+n*(n-1)//2)
                    assert d['work']==expected
                    work+=expected
assert work==R['work']
print(json.dumps(dict(checked=checked,work=work,transfer=transfer,active=active,growth=growth,results=out),indent=1))
