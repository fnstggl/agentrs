"""Check paired statistics and distinguish correcting from spoiling delay assignments."""
from audit_suspect import ROOT, rows
import numpy as np
import json

def draws(n):
    z = (107220 + np.arange(1, 10000*n+1, dtype=np.uint64)*0x6d2b79f5).astype(np.uint32)
    t = (z ^ (z >> 15)) * (z | 1)
    t ^= t + (t ^ (t >> 7)) * (t | 61)
    p = (t ^ (t >> 14)).reshape(-1, n).astype(float)/2**32
    return (2 * np.floor(p*(n//2)) + np.arange(n)%2).astype(int)

panel=sum((rows('rival_'+str(i)+'.jsonl') for i in range(32)),[])
v=rows('rival_check.jsonl')
assert [h['i'] for h in panel]==[h['i'] for h in v]==list(range(107000,107192))
result=json.loads((ROOT/'rival_results.json').read_text())
picks=[x for h in panel for x in h['out']]
info=[x for h in v for x in h['routes']]
assert len(picks)==len(info)==384
d=draws(192)
A={}
stat={}
for name,r in result['report'].items():
    A[name]=np.array([x['result'][str(x['pick'][name])]['loss'] for x in picks]).reshape(192,2,2).mean(1)
    np.testing.assert_allclose(A[name].mean(0),r['mean'],atol=1e-12,rtol=0)
    stat[name]=dict(recovered=sum(x['correct'][name] and not x['initial'] for x in info),
                    spoiled=sum(x['initial'] and not x['correct'][name] for x in info))
def verify(a,b,pairs):
    diff=A[a]-A[b]
    q=np.quantile(diff[d].mean(1),[.025,.975],axis=0)
    for i,ref in enumerate(pairs):
        np.testing.assert_allclose(q[:,i],[ref['lo'],ref['hi']],atol=1e-12,rtol=0)
        assert ref['passed']==(min(q[0,i],diff[::2,i].mean(),diff[1::2,i].mean(),np.delete(diff[:,i],diff[:,i].argmax()).mean())>0)
for k,r in result['diff'].items():
    verify(k,'learn',r)
for k,a,b in [('baseStop','base','stop'),('haltStop','halt','stop'),('fixed','base','fixed')]:
    verify(a,b,result['other'][k])
print(json.dumps(dict(checks=sum(x['tests'] for x in v),max_error=max(x['err'] for x in v),
                     wrong_at_11=sum(not x['initial'] for x in info),
                     beyond_one_edit=sum(not x['reachable'] for x in info),
                     best_paid_hindsight=np.mean([x['best'] for x in info],axis=0).tolist(),
                     delay_transitions=stat),indent=2))
