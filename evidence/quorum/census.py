"""Count all roots with a second algorithm. Rebuild conditional utilities from masks."""
import ctypes as c
from functools import lru_cache
from itertools import combinations
import sys
import numpy as np
from .review.read_row import bits,all_outputs,raw,evolve,normal,TRIALS
from .review.read_world import world
from .records import CACHE,archive,read,digest,canonical,measure,require

BUYERS=('rival','active','balanced','code')


@lru_cache
def native():
    f=c.CDLL(str(CACHE/'census.so')).expand
    f.restype=c.c_int
    f.argtypes=[c.c_void_p,c.c_void_p,c.c_int,c.c_void_p,c.c_void_p]
    return f


def rows(x,y,mode):
    a=np.array(x,'u4')
    b=np.array(y,'u4')
    require(a.shape==b.shape==(12,) and mode in (2,3),'domain')
    z=np.empty((2048,12,3),'i4')
    steps=c.c_longlong(0)
    n=native()(a.ctypes.data,b.ctypes.data,mode,z.ctypes.data,c.byref(steps))
    return (None if n<0 else z[:n].tolist()), steps.value


def check(t,fit,n):
    x=bits(t['x'][:n])
    y=bits([a^t['y'][0] for a in t['y'][:n]])
    w=fit['work']
    require(w['complete'] and w['disagreements']==0,'reported coverage')
    require(x!=y and w['counts'][:2]==[0,0],'literal')
    once=[sum(evolve(1,[r],x,1)==(y[i],) for r in combinations(range(12),3) if i not in r)
          for i in range(12)]
    require(once==w['once_sizes'] and 0 in once,'once')
    steps=[]
    support=[]
    origins=world(t['g'],t['k'])[0]
    mode=origins[0]
    truth=[mode,[list(normal(mode,v)) for v in origins[1]]]
    for m in (2,3):
        found,work=rows(x,y,m)
        steps.append(work)
        if found is None:
            return dict(verified=False,steps=steps)
        require(w['counts'][m]==len(found),'number')
        for r in found:
            require(evolve(m,r,x,2)==y,'paid')
            support.append([m,r])
    require(len(set(map(canonical,support)))==len(support) and truth in support and
            fit['s'] in support,'membership')
    # Each law is checked. Report a conditional optimum only for a pure support.
    require(all(m==mode for m,r in support),'single law')
    z=[raw(all_outputs(m,r)) for m,r in support]
    a=np.unpackbits(np.frombuffer(b''.join(z),'u1').reshape(len(z),-1),axis=1)
    count=a.sum(axis=0)
    best=1-np.minimum(count,len(a)-count).mean()/len(a)
    mean=1-np.where(a,len(a)-count,count).mean(1)/len(a)
    picked=support.index(fit['s'])
    require(mean[picked]==mean.max() and abs(best-w['conditional_upper'])<1e-10
            and abs(mean[picked]-w['conditional_mean'])<1e-10,'conditional score')
    # A separator anywhere in the paid domain is useful even if never chosen.
    possible=[evolve(m,r,TRIALS,2) for m,r in support]
    distinct=len(set(possible))
    split=[]
    for j in range(len(z)):
        how=0
        for h in range(12):
            how|=possible[j][h]^possible[picked][h]
        split.append((how&-how).bit_length()-1 if how else None)
    return dict(verified=True,steps=steps,competitor=picked,truth=support.index(truth),
                paid_classes=distinct,goal_classes=len(set(z)),separators=split,
                n=len(support),upper=float(best),selected=float(mean[picked]),
                structures=support,digest=digest(canonical(support)))


def run(buyer):
    tapes=read('buy-'+buyer)
    fits=read('challenge-'+buyer)
    def unit(g,k):
        if k not in ('Relay','Lag'):
            return dict(g=g,k=k,skip=True)
        results={}
        for n,s in ((16,''),(32,'-cold')):
            f=fits[g,k]['arms']['compatible'+s]
            info,bill=measure(check,tapes[g,k],f,n)
            results[str(n)]=dict(info,cost=bill,artifact=f['sha'])
        return dict(g=g,k=k,results=results)
    archive('audit-'+buyer,unit)


if __name__=='__main__':
    for b in sys.argv[1:] or BUYERS:
        run(b)
