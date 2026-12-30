"""Post-hoc information bound conditional on each paid prefix. No grading input to the learner."""
import json,math,sys
from collections import Counter
from .audit import expected,partitions,require
from .device import goals

def mass(p):
    k=max(p)+1
    return math.prod(Counter(p).values())*math.factorial(k)/math.perm(8,k)/k**(8-k)/4

def memo(p,alias,purchases,qs):
    if any(expected(w,p,alias)!=y for w,y in purchases):
        return None
    return tuple(expected(w,p,alias) for w in qs)

def bound(r,layouts,n):
    # Give the judge the true mode, polarity and map generator. Conditional
    # on the prefix, an adaptive buyer's path adds no further evidence.
    alias=r['kind']=='alias'
    paid=[(l['word'],l['y']) for l in r['logs'][:n]]
    qs=goals(r['seed'])
    compatible=[]
    for p,m in layouts:
        v=memo(p,alias,paid,qs)
        if v is not None:compatible.append((m,v))
    z=sum(m for m,v in compatible)
    q=[sum(m*v[i] for m,v in compatible)/z for i in range(len(qs))]
    code=r['out'][str(n)]['deploy']['live'][2]
    risk=sum((1-a if (code>>i)&1 else a) for i,a in enumerate(q))/len(q)
    floor=sum(min(a,1-a) for a in q)/len(q)
    require(0<=floor<=risk+1e-10)
    # Even a label-aware oracle on two frozen output buckets can only
    # choose a majority per bucket. The live head can be constant, so use
    # the pre-fit feature from the actual selected partition.
    key=r['states']['16']['index']
    p,a=KEYS[key]
    confusion=Counter((expected(w,p,a),(r['truth']>>i)&1) for i,w in enumerate(qs))
    errors=sum(min(confusion[x,0],confusion[x,1]) for x in range(2))
    return dict(n=n,seed=r['seed'],kind=r['kind'],support=len(compatible),floor=floor,
                risk=risk,actual_errors=len(qs)-r['out'][str(n)]['correct']['live'],oracle_errors=errors)

KEYS=[(p,b) for p in partitions() for b in range(1+int(max(p)<7))]
if __name__=='__main__':
    with open(sys.argv[1]) as f:
        next(f)
        rows=list(map(json.loads,f))
    layouts=[(p,mass(p)) for p in partitions() if 2<=max(p)+1<=5]
    for k in ('alias','evict'):
        for n in (16,32):
            data=[bound(r,layouts,n) for r in rows if r['kind']==k]
            require(len(data)==12)
            summary=dict(kind=k,n=n,expected_error=sum(r['risk'] for r in data)/12,
               optimal_error=sum(r['floor'] for r in data)/12,
               observed=sum(r['actual_errors'] for r in data),unfixable=sum(r['oracle_errors'] for r in data))
            print(json.dumps(dict(summary=summary,records=data)))
