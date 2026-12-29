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

H=sum((rows(f'judge_{j}.jsonl') for j in range(24)),[])
V=rows("judge_check.jsonl")
assert [r['id'] for r in H]==list(range(4100,4196))
keys=['corner','smooth']
assert [(r['id'],r['key']) for r in V]==[(h['id'],k) for h in H for k in keys]
assert all(r['runs']==24 for r in V) and sum(r['full'] for r in V)==384
results=json.loads((ROOT/'judge_results.json').read_text())
W=json.loads((ROOT/'judge_weights.json').read_text())
D=draws(96)
for h in H:
    for k in keys:
        for arm in ['active','random']:
            x=h['data'][k][arm]
            a=x['proposal']['asks']
            b=np.array(x['proposal']['base'])
            def decide(sign):
                u,v=[sign*np.tanh(((y-q['old'])**2-(y-q['revised'])**2)/(.008+.5*(q['old']-q['revised'])**2)) for y,q in zip(x['y'],a)]
                m=(u+v)/2
                f=np.r_[b,m,m*min(abs(u),abs(v)),m*u*v,u*v,m*b[2:5]]
                return 'full' if f@W['full']>=0 else 'original'
            assert x['choices']['agent']==x['choices']['back']==decide(1)
            assert x['choices']['cross']==decide(-1)
            assert x['choices']['blind']==('full' if b@W['blind']>=0 else 'original')
def score(r,name,kinds,t):
    def val(n):
        return np.mean([r['record'][j]['mix'][t] if n=='mix' else r['record'][j][n]['loss'][t] for j in kinds])
    return min(val('original'),val('full')) if name=='oracle' else val(r['choices'].get(name,name))
out={'verified':0,'refit_checks':sum(r['full'] for r in V),'rosters':sum(r['runs'] for r in V),'details':{}}
for group,rows_ in results['tests'].items():
    key,kind=group.split('_')
    selected=keys if key=='both' else [key]
    kinds=['familiar','changed'] if kind=='related' else [kind]
    for t,n in enumerate(['16','32']):
        d={}
        for method,m in rows_[n].items():
            arm,name=method.split('_')
            arr=np.array([[score(h['data'][k][arm],name,kinds,t) for k in selected] for h in H])
            d[method]=arr.mean(1)
            assert abs(d[method].mean()-m['loss'])<1e-12
        v=out['details'][group+n]={}
        for method,m in rows_[n].items():
            z=d[method]-d['active_agent']
            lo,hi=np.sort(z[D].mean(1))[[249,9750]]
            ref=m['gap']
            np.testing.assert_allclose([lo,hi,z.mean()],[ref['lo'],ref['hi'],ref['mean']],rtol=0,atol=1e-12)
            assert ref['positive']==bool(min(lo,z[::2].mean(),z[1::2].mean(),np.delete(z,z.argmax()).mean())>0)
            out['verified']+=1
            v[method]=[int((z>0).sum()),int((z<0).sum()),float(np.median(z)),float(np.sort(z)[:-3].mean())]
print(json.dumps(out,indent=1))
