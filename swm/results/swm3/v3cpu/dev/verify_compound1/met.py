import json,numpy as np
B='/home/user/agentrs/swm/results/swm3/v3cpu/runs/'
rows=[]
for h in range(24):
    L=json.load(open(f'{B}founder1/life.{h}.json'))
    for c in (0,1):
        r=json.load(open(f'{B}compound1/c.{h}.{c}.json'))['loss']; n=L['order'][:4].count(L['ops'][c])
        d=lambda a,b,m='1024': r[b][m]-r[a][m]
        rows.append((h,c,n,d('after 16','after 4'),d('after 16','replay'),d('replay','after 4'),d('after 16','scratch, triples'),d('after 4','scratch, triples'),d('after 16','foreign'),d('after 16','raw, strong')))
A=np.array(rows)
print('n met | count | a16-a4 | a16-replay | replay-a4 | a16-triples | a4-triples | a16-foreign')
for n in range(5):
    q=A[A[:,2]==n]; 
    if len(q): print(n,len(q),q[:,3:].mean(0).round(3), 'se',(q[:,3:].std(0,ddof=1)/len(q)**.5).round(3) if len(q)>1 else '')
t={'corr lead16/triples with share f': None}
import os
f='/tmp/claude-0/s/586355047453/scratchpad/verify_compound1/share.npy'
if os.path.exists(f):
    s=np.load(f)[:,0]; print('corr(share of g by f alone, lead over triples)',np.corrcoef(s,A[:,6])[0,1]); 
    for lo,hi in ((0,.1),(.1,.4),(.4,1)): 
        m=(s>=lo)&(s<hi); print(lo,hi,m.sum(),A[m][:,[6,8,9]].mean(0).round(3))
a=A[:,4]; print('comps a16>replay',(a>0).sum(),'median',np.median(a).round(4),'top3 sum share',np.sort(a)[-3:].sum()/a.sum())
from scipy import stats
def iv(d): n=len(d);q=stats.t.ppf(.975,n-1)*d.std(ddof=1)/n**.5; return f'{d.mean():+.4f} [{d.mean()-q:+.4f},{d.mean()+q:+.4f}] n={n}'
for name,j in (('a16-a4',3),('a16-replay',4),('a16-triples',6)):
    for lab,m in (('met>=2',A[:,2]>=2),('met<=1',A[:,2]<=1)):
        print(name,lab,'histories as units',iv(np.array([A[m&(A[:,0]==h)][:,j].mean() for h in range(24) if (m&(A[:,0]==h)).any()])))
