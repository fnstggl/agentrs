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

J=sum((rows(f'joint_{j}.jsonl') for j in range(24)),[])
assert [h['id'] for h in J]==list(range(8100,8196))
D=draws(len(J))
def delta(d):
    lo,hi=np.sort(d[D].mean(1))[[249,9750]]
    return dict(mean=float(d.mean()),lo=float(lo),hi=float(hi),omit=float(np.sort(d)[:-1].mean()),median=float(np.median(d)),wins=int((d>0).sum()),ok=bool(min(lo,np.sort(d)[:-1].mean(),d[::2].mean(),d[1::2].mean())>0))

scores=dict(ms=sum(h['ms'] for h in J),paths=sorted(set(h['paths'] for h in J)))
arms=['early','initial','ordinary','joint','replay','swapped','foreign','mix']
for h in J:
    assert len(h['results'])==3
    for r in h['results']:
        assert r['choice']['joint']==r['lead'][0][0]
        assert r['choice']['ordinary']==r['simple'][0][0]
        assert set(r['choice'])==set(arms[:-1])
        for n in ['24','32']:
            z=r['losses'][n]
            assert all(np.isfinite(a) and a>=0 for a in z.values())
            for a,k in r['choice'].items():
                for b,i in r['choice'].items():
                    if k==i: assert z[a]==z[b]
for tag,ids in [('all',[0,1,2]),('unchanged',[0]),('shift',[1,2])]:
    Z=[[h['results'][i] for i in ids] for h in J]
    flat=sum(Z,[])
    g=scores[tag]=dict(available=sum(r['truth']>=0 for r in flat),n=len(flat))
    v={}
    for arm in arms:
        a=v[arm]=np.array([[[r['losses'][n][arm] for n in ['24','32']] for r in z] for z in Z]).mean(axis=1)
        g[arm]=dict(mean=a.mean(0).tolist())
        if arm!='mix':
            right=lambda r:r['truth']==r['choice'][arm]
            g[arm].update(exact=sum(map(right,flat)),refit_terms=sum(r['cost'][str(r['choice'][arm])] for r in flat),
                wrong_fraction_of_mse=sum(r['losses']['32'][arm] for r in flat if not right(r))/sum(r['losses']['32'][arm] for r in flat))
    for arm in arms:
        g[arm]['vs_joint']=[delta(x) for x in (v[arm]-v['joint']).T]
    g['early_vs_ordinary']=[delta(x) for x in (v['early']-v['ordinary']).T]
    g['joint_disagreements']=sum(r['choice']['ordinary']!=r['choice']['joint'] for r in flat)
    g['joint_mse_without_true_option']=sum(r['losses']['32']['joint'] for r in flat if r['truth']<0)/sum(r['losses']['32']['joint'] for r in flat)
def wins(*names):
    return all(x['ok'] for a in names for x in scores['all'][a]['vs_joint'])
scores['protected']=all(x['lo']>-.005 for k in ['unchanged','shift'] for x in scores[k]['ordinary']['vs_joint'])
scores['mechanism']=wins('ordinary','foreign') and scores['protected']
scores['evidence']=wins('initial','replay','swapped')
scores['simple']=all(x['ok'] for x in scores['all']['early_vs_ordinary'])
print(json.dumps(scores,indent=1))
