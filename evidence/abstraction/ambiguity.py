"""Post-hoc prefix audit. Inspect only recorded replies, never unbought labels.
Group all consistent binary heads by their predictions on the offered rows.
"""
import json,numpy as np
from audit import PROGRAMS,replay
from induced import values
from collections import Counter
R=list(map(json.loads,open('records.jsonl')))[2:]

def audit(r):
    y,words,_=replay(r['index'])
    xs=[np.array([[(i//d)%8 for d in (1,8,64,512)] for i in seq]) for seq in words]
    slot=values(xs,PROGRAMS)[0]
    candidates=np.vstack([slot,1-slot,np.zeros((1,len(y)),int),np.ones((1,len(y)),int)])
    t=r['paid'][:8]
    path=[]
    def measure():
        ok=np.flatnonzero((candidates[:,t]==y[t]).all(1))
        assert len(ok)>0
        versions=np.unique(candidates[ok,:64],axis=0)
        joint=np.unique(candidates[ok,128:],axis=0)
        return versions,len(joint)
    for j,a,plan,label,k in r['path']:
        v,n=measure()
        splits=np.minimum(v.sum(0),len(v)-v.sum(0))
        path.append([len(v),n,int(splits[a]),int(splits.max())])
        t=t+[a]
    v,n=measure()
    locked=r['locked']['live']
    answer=np.array(r['heads']['16'])[slot[locked]]
    score=int((answer[128:]==y[128:]).sum())
    assert score==r['counts']['16']['live'][1]
    return dict(index=r['index'],policy=r['policy'],path=path,offers=len(v),long=n,
                errors=128-score,paid_misses=int((answer[t]!=y[t]).sum()))

for method in ('planned','split','passive','blind'):
    q=[audit(r) for r in R if r['policy']==method]
    steps=sum([r['path'] for r in q],[])
    print(method,'unresolved (offer, long)',dict(Counter((r['offers'],r['long']) for r in q)),
          'paid misses',sum(r['paid_misses'] for r in q),
          'informative when possible',sum(i>0 for k,n,i,m in steps),'/',sum(m>0 for k,n,i,m in steps))
    if method in ('planned','split'):
        for r in q:
            if r['errors']:print(r)
