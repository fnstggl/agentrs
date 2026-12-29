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

H=sum((rows(f'rewire_{j}.jsonl') for j in range(24)),[])
assert [r['id'] for r in H]==list(range(5100,5196))
T={(r['id'],r['key']):r for r in rows('adapt_trace.jsonl')}
D=draws(96)
def delta(d):
    lo,hi=np.sort(d[D].mean(1))[[249,9750]]
    return [float(v) for v in (d.mean(),lo,hi,np.sort(d)[:-1].mean())]
out={'ms':sum(h['ms'] for h in H)}
for tag,ks in [('all',['familiar','changed','misleading','stable']),('related',['familiar','changed']),('stable',['stable']),('misleading',['misleading'])]:
    counts={}
    wrong=[]
    for h in H:
        for key in ['corner','smooth']:
            o=T[h['id'],key]
            assert o['chosen']==h[key]['tree']
            for k in ks:
                r=h[key]['record'][k]
                assert abs(o['cases'][k][0]-r['locked'][1])<1e-12
                for arm,d in [('live',r['d']),('replay',h[key]['replay'])]:
                    c=counts.setdefault(arm,dict(changed=0,correct=0,wrongInitially=0,broken=0))
                    c['changed']+=int(d['changed'])
                    c['correct']+=int(d['tree']==o['tree'] and not o['same'])
                    c['broken']+=int(d['tree']!=o['tree'] and o['same'])
                    c['wrongInitially']+=int(not o['same'])
                    if d['tree']==o['tree']:
                        assert abs(o['cases'][k][1]-r[arm][1])<1e-12
                if not o['same'] or r['d']['changed']:
                    wrong.append([h['id'],key,k,o['same'],r['d']['best']==o['tree'],r['d']['logRatio'],*r['locked'],*r['live']])
    z={a:np.array([[h[key]['record'][q][a] for key in ['corner','smooth'] for q in ks] for h in H]).mean(1) for a in ['locked','live','replay']}
    out[tag]=dict(loss={n:v.mean(0).tolist() for n,v in z.items()},gain={n:[delta(d) for d in (v-z['live']).T] for n,v in z.items() if n!='live'},counts=counts)
    if tag=='all':
        out['cases']=wrong
print(json.dumps(out,indent=1))
