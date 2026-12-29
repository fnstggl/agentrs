import json, os, math
from collections import defaultdict
import numpy as np
from scipy import stats
B='/home/user/agentrs/swm/results/swm3/v3cpu/'
R={}
for h in range(24):
    for c in (0,1): R[h,c]=json.load(open(f'{B}runs/compound1/c.{h}.{c}.json')); assert (R[h,c]['history'],R[h,c]['number'])==(h,c)
rep=json.load(open(B+'RESULT_compound1.json'))
for r in R.values():
    for o in ('after 16','foreign','replay','after 4'):
        pick=o if r['kept'][o]<=r['kept']['scratch, triples'] else 'scratch, triples'
        r['loss'][o+' or scratch']=r['loss'][pick]
rng=np.random.default_rng(1)
def unit(a,b,m,keep=None):
    out=[]
    for h in range(24):
        if keep and h not in keep: continue
        v=[R[h,c]['loss'][b][m]-R[h,c]['loss'][a][m] for c in (0,1) if a in R[h,c]['loss'] and b in R[h,c]['loss']]
        if v: out.append(sum(v)/len(v))
    return np.array(out)
def show(a,b,m,name=None,keep=None):
    d=unit(a,b,m,keep); n=len(d); s=d.std(ddof=1)/math.sqrt(n); q=stats.t.ppf(.975,n-1)*s
    pos=int((d>0).sum()); p=stats.binomtest(pos,int((d!=0).sum()),.5).pvalue
    bo=np.percentile(d[rng.integers(0,n,(20000,n))].mean(1),[2.5,97.5]); w=stats.wilcoxon(d).pvalue
    r=rep['contrasts'].get(name or f'{a} over {b}',{}).get(m)
    ok='' if keep else ('MATCH' if r and max(abs(x-y) for x,y in zip(r,(d.mean(),d.mean()-q,d.mean()+q)))<1.01e-4 else f'DIFF {r}')
    print(f'{a:20s} > {b:28s} {m:5s} n={n} {d.mean():+.4f} [{d.mean()-q:+.4f},{d.mean()+q:+.4f}] boot[{bo[0]:+.4f},{bo[1]:+.4f}] sign {pos}/{n} p={p:.1e} wil={w:.1e} min={d.min():+.3f} {ok}')
print('1'); [show('after 16',b,m) for b in ('scratch, triples','scratch, pairs','foreign') for m in ('32','128','1024')]
print('2'); [show('after 16',b,m) for b in ('after 4','replay') for m in ('32','128','1024')]; show('replay','after 4','1024')
print('3'); show('after 16 or scratch','scratch, triples','1024'); show('foreign or scratch','scratch, triples','1024'); show('foreign or scratch','scratch, triples','32'); show('foreign or scratch','scratch, triples','128')
print('4'); show('after 16','library','1024'); show('after 16','library','128')
print('5'); [show('after 16','scratch, five deep problems',m) for m in ('32','128','1024')]
print('5b'); [show('after 4','scratch, five deep problems',m,'after 4 over scratch, five deep problems (equal labels)') for m in ('32','128','1024')]
print('6'); [show('after 16','raw, strong',m) for m in ('32','128','1024')]
print('extra'); show('after 16','true inner ones','1024'); show('after 16','true inner ones','128'); show('scratch, triples','raw, strong','1024'); show('scratch, triples','raw, strong','128');show('after 4','raw, strong','1024');show('after 4','raw, strong','128')
print('drop screened 0-3'); keep=set(range(4,24)); [show(a,b,'1024',keep=keep) for a,b in (('after 16','scratch, triples'),('after 16','replay'),('after 16','after 4'),('after 16','raw, strong'))]
five=[k for k in R if 'scratch, five deep problems' in R[k]['loss']]; lib=[k for k in R if 'library' in R[k]['loss']]
print('five in',five); print('lib ok',lib==[(h,h%2) for h in range(24)],'five ok',five==[(h,h%2) for h in range(24) if h%4<2])
mx=max(abs(rep['loss'][q][m]-np.mean([r['loss'][q][m] for r in R.values() if q in r['loss']])) for q in rep['loss'] for m in rep['loss'][q]); print('max diff mean losses',mx)
# lead change
for a,b in (('32','128'),('128','1024'),('32','1024')):
    d=unit('after 16','raw, strong',b)-unit('after 16','raw, strong',a); n=len(d);q=stats.t.ppf(.975,n-1)*d.std(ddof=1)/n**.5; print('lead change',a,b,round(d.mean(),4),round(d.mean()-q,4),round(d.mean()+q,4))
