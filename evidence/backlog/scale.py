"""Recheck calibration while preserving both original competitors."""
import sys
import numpy as np
from . import infer
from .compile import emit
from .records import archive,read,canonical,digest,measure,total,require

METHODS=('level','prior','refined')


def estimate(m,y,penalty):
    x=m.astype(float)
    d=np.full(14,float(penalty))
    d[1]*=.625
    v=np.linalg.solve(x.T@x+np.diag(d),10*(x.T@y))
    v[0]=0
    return v


def choose(x,y,method):
    infer.history(x,y)
    a,b=np.asarray(x),np.asarray(y)
    best,value=infer.control(a,b)
    trials=0
    rows=[]
    for v in infer.DENY:
        w=[v,infer.ACCEPT]
        m=infer.matrix(x,y,w,infer.READ)
        r=estimate(m,b.ravel(),10 if method=='level' else 40)
        if method=='refined':
            p,count=infer.refine(m,b.ravel(),r)
            trials+=count
        else:
            p=np.clip(r.round(),-2,2).astype(int)
            trials+=1
        loss=float(infer.ll(m@p,b.ravel()))
        s=[-1,p.tolist(),w,infer.READ]
        rows.append([s,loss])
        if loss>value:
            best,value=s,loss
    return best,dict(entries=rows,trials=trials)


def unit(t):
    arms={}
    for n,suffix in ((16,''),(32,'-cold')):
        x,y=t['x'][:n],t['y'][:n]
        for name in METHODS:
            (s,log),w=measure(choose,x,y,name)
            v,c=measure(emit,s)
            arms[name+suffix]=dict(v,cost=total(c,w),work=log,prefix=digest(canonical([x,y])))
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


if __name__=='__main__':
    for name in sys.argv[1:]:
        t=read('buy-'+name)
        archive('scale-'+name,lambda g,k:unit(t[g,k]))
