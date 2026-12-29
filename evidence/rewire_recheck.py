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

T={(r['id'],r['key']):r for r in rows('adapt_trace.jsonl')}
H=sum((rows(f'rewire_{j}.jsonl') for j in range(24)),[])
D=draws(96)
def stats(d):
    lo,hi=np.sort(d[D].mean(1))[[249,9750]]
    return [float(v) for v in (d.mean(),lo,hi,np.sort(d)[:-1].mean())]
moves=[]
scores={a:[] for a in ('original','initial','checked','replay')}
for h,r in zip(H,rows('rewire_check.jsonl'),strict=True):
    assert h['id']==r['id']
    by={a:[] for a in scores}
    for k in ('corner','smooth'):
        for q,x in h[k]['record'].items():
            actual=T[h['id'],k]
            z=r[k].get(q)
            assert x['d']['changed']==(z is not None)
            if z:
                assert z['pick']['first']==x['d']
                use=z['pick']['chosen']!=h[k]['tree']
                assert z['loss']==(x['live'] if use else x['locked'])
                moves.append(dict(id=h['id'],key=k,task=q,originalCorrect=actual['same'],candidateCorrect=x['d']['tree']==actual['tree'],accepted=use,first=x['d']['logRatio'],second=z['pick']['ratio']))
            by['original'].append(x['locked'])
            by['initial'].append(x['live'])
            by['checked'].append(z['loss'] if z else x['locked'])
            by['replay'].append(x['replay'])
    for a,v in by.items():
        scores[a].append(np.mean(v,axis=0))
out={a:{'loss':np.mean(v,axis=0).tolist(),'vsChecked':[stats(d) for d in (np.array(v)-scores['checked']).T]} for a,v in scores.items()}
print(json.dumps(dict(arms=out,decisions=moves),indent=1))
