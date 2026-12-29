"""Independently check memory transfer and acquisition costs."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).parent

def rows(name):
    return [json.loads(s) for s in (ROOT/name).read_text().splitlines()]

def draws(n):
    z = (536017 + np.arange(1, 10000*n+1, dtype=np.uint64)*0x6d2b79f5).astype(np.uint32)
    t = (z ^ (z >> 15)) * (z | 1)
    t ^= t + (t ^ (t >> 7)) * (t | 61)
    p = (t ^ (t >> 14)).reshape(-1, n).astype(float)/2**32
    return 2*np.floor(n*p/2).astype(int)+np.arange(n)%2

H=sum((rows(f'internal_{j}.jsonl') for j in range(24)),[])
V=rows('internal_check.jsonl')
assert [h['id'] for h in H]==[v['id'] for v in V]==list(range(900,996))

results=json.loads((ROOT/'internal_results.json').read_text())
D=draws(96)
def score(d):
    lo,hi=np.sort(d[D].mean(axis=1))[[249,9750]]
    return [float(x) for x in [d.mean(),lo,hi]]
def verify(d,ref):
    np.testing.assert_allclose(score(d),[ref['mean'],ref['lo'],ref['hi']],rtol=0,atol=1e-12)
    assert ref['positive']==(ref['lo']>0 and np.delete(d,d.argmax()).mean()>0 and d[::2].mean()>0 and d[1::2].mean()>0)
out={}
for k in ['inside','stable','outer','middle','deep']:
    K=['middle','deep'] if k=='inside' else [k]
    def arr(f):
        return np.array([[f(h['record'][s],s) for s in K] for h in H])
    r=results[k]
    arms={}
    for a,z in r['report'].items():
        L=arr(lambda x,s:x['result'][a]['loss']).mean(axis=1)
        np.testing.assert_allclose(L.mean(axis=0),z['loss'])
        M=arr(lambda x,s:x['result'][a]['depth']==(['stable','outer','middle','deep'].index(s)-1)).mean(axis=1)
        arms[a]=dict(last=L[:,-1],cold=arr(lambda x,s:x['result'][a]['cold']).mean(1),curve=L[:,1:].mean(1),match=M)
    for a,z in r['contrast'].items():
        for j in ['last','cold','curve']:
            verify(arms[a][j]-arms['active'][j],z[j])
        verify(arms['active']['match']-arms[a]['match'],z['localization'])
    verify(arr(lambda x,s:x['ref']).mean(1)-arms['active']['cold'],r['versusRestart'])
    errors=arr(lambda x,s:x['result']['active']['loss'])
    have=arr(lambda x,s:x['result']['active']['edits'])
    keep=arr(lambda x,s:x['result']['keep']['loss'])
    exact=np.array([v['exact'] for v in V])
    out[k]=dict(edited=(have>0).sum(axis=(0,1)).tolist(),
        first_edit_harm=float((errors[:,:,1]-keep[:,:,1]).mean()),
        reached01=(errors<=.01).sum(axis=(0,1)).tolist(),
        first_harm_over_01=int((errors[:,:,1]-errors[:,:,0]>.01).sum()),
        final_harm_over_01=int((errors[:,:,-1]-errors[:,:,0]>.01).sum()),
        right_exact=int(np.rint(len(K)*arms['active']['match'][exact].sum())),
        exact_error=float(errors[exact,:,-1].mean()),wrong_error=float(errors[~exact,:,-1].mean()),
        exact_gain_over_output=float((arms['outer']['last']-arms['active']['last'])[exact].mean()))
out.update(exact=sum(v['exact'] for v in V),checks=sum(v['count'] for v in V),max_error=max(v['max'] for v in V))
print(json.dumps(out,indent=2))
