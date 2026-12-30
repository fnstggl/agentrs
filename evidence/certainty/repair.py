from lab.certainty import *
from lab.span import closure
from collections import Counter
import sys
G,Y,N=generate(4)
D,_=responses(G,Y,6)
rng=np.random.default_rng(318)
def plan(r,t,positive=False,noise=False):
    if len(r)<=16+positive:return {}
    if not t:
        v=closure(G[r].tolist(),Y[r].tolist(),[((),positive)])
        return {} if len(v.rows)<=16+positive else None
    X=D[r]
    z=X.sum(0,dtype=int)
    j=np.abs(len(r)-2*z).argmin()
    if noise:
        m=np.where(z*2<=len(r),X,1-X)
        p=rng.uniform(-.3,2.5)
        a=(1.+m.sum(1))**(-p)
        d=a@X
        score=np.minimum(d,a.sum()-d)
        j=(score*rng.uniform(1,1.35,len(z))).argmax()
    for b in [int(2*z[j]>=len(r)),int(2*z[j]<len(r))]:
        sub=plan(r[X[:,j]==b],t-1,positive or b,noise)
        if sub==None:return None
    return {}
def test(r,t,p=0):
    if len(r)<=16+p:return []
    if t==0:return [(t,len(r))] if plan(r,t,p)==None else []
    X=D[r];z=X.sum(0,dtype=int);j=np.abs(len(r)-2*z).argmin()
    v=test(r[X[:,j]==0],t-1,p)+test(r[X[:,j]==1],t-1,1)
    if v and t<=11:
        for i in range(120):
            if plan(r,t,p,True)!=None:
                print('solved',t,len(r),i,flush=True)
                return []
        print('open',t,len(r),len(v),flush=True)
    return v
print(test(np.arange(len(G)),16))
