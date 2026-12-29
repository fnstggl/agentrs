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

J=sum((rows(f'confirm_{j}.jsonl') for j in range(24)),[])
assert [h['id'] for h in J]==list(range(7100,7196))
D=draws(len(J))
def delta(d):
    lo,hi=np.sort(d[D].mean(1))[[249,9750]]
    return dict(mean=float(d.mean()),lo=float(lo),hi=float(hi),omit=float(np.sort(d)[:-1].mean()),median=float(np.median(d)),wins=int((d>0).sum()),ok=bool(min(lo,np.sort(d)[:-1].mean(),d[::2].mean(),d[1::2].mean())>0))
count=0
for r in J:
    for i,a in enumerate(r['results']):
        assert a['accuracy']==[p==a['truth'] for p in a['proposal']]
        for key,m,v in [('plain',a['y'],a['v']),('swapped',r['results'][1 if i==0 else 3-i]['y'],a['v']),('replay',a['base'],a['priorV'])]:
            v=np.array(v)
            d=(v[0]-m)**2-(v[1]-m)**2
            assert int(np.mean(d)>0)==a['weights'][key]
            assert int(np.mean(np.tanh(d/(.003+(v[0]-v[1])**2)))>0)==a['weights']['vote' if key=='plain' else key+'Vote']
            count+=2
out={'ms':sum(h['ms'] for h in J),'verified':count}
for tag,ks in [('unchanged',[0]),('shift',[1,2]),('all',[0,1,2])]:
    group=out[tag]={}
    results={}
    for arm in ['plain','vote','live','best','mix','replay','replayVote','swapped','swappedVote']:
        rows_=[[h['results'][i] for i in ks] for h in J]
        v=np.array([[[z['losses'][t][arm] for t in ('24','32')] for z in rr] for rr in rows_]).mean(1)
        results[arm]=v
        group[arm]=dict(mean=v.mean(0).tolist())
        if arm!='mix':
            b=np.array([[z['accuracy'][z['weights'][arm]] for z in rr] for rr in rows_])
            group[arm].update(correct=int(b.sum()),paired=int(b.all(1).sum()))
    for arm,v in results.items():
        for n in ['plain','vote']:
            group[arm]['vs'+n]=[delta(d) for d in (v-results[n]).T]
    group['different']=sum(z['different'] for rr in rows_ for z in rr)
    group['upper']=sum(any(z['accuracy']) for rr in rows_ for z in rr)
out['compromise']=all(out['all'][name]['vsvote'][i]['ok'] for name in ('live','best','mix') for i in [0,1])
out['feedback']=all(out['all'][name]['vsvote'][i]['ok'] for name in ('replayVote','swappedVote') for i in [0,1])
out['protected']=all(out[k][name]['vsvote'][i]['lo']>-.005 for k,name in [('shift','best'),('unchanged','live')] for i in [0,1])
out['outperforms_mse']=all(out['all']['plain']['vsvote'][i]['ok'] for i in [0,1])
print(json.dumps(out,indent=1))
