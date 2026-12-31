"""Separate generation from the selector. No host data or access to goals."""
from functools import lru_cache
import ctypes as ct
import numpy as np
from .review.design import NAMES,P,L
from .records import require,CACHE,measure,canonical,digest,total
from . import guide
from .fit import single
from .compile import emit
from intensity.train import signature


@lru_cache(None)
def native():
    c=ct.CDLL(str(CACHE/'bank.so'))
    c.sample_bank.argtypes=[ct.c_int,P,P,ct.c_int,ct.c_int,P,P,P,L,P]
    c.sample_bank.restype=None
    return c


def generate(x,y,kind):
    n=len(x)
    a,b=np.array(x),np.array(y)
    require(a.shape==b.shape==(n,8) and 1<=n<=32 and a.min()>=0 and a.max()<1<<30 and
            b.min()>=0 and b.max()<=1,'order')
    old,log=single(x,y)
    if not log['error']:
        return dict(mode=0,offers=[old[1]],errors=[0],work=log,center=0)
    mode=1 if np.any(b[:,0]^b[0,0]) else 2
    idx=('free','block','long').index(kind)
    out=(ct.c_int*(30*544))()
    err=(ct.c_int*544)()
    pick=(ct.c_int*1)()
    w=(ct.c_longlong*20)()
    paths=(ct.c_int*12)()
    native().sample_bank(n,(ct.c_int*a.size)(*a.ravel()),(ct.c_int*b.size)(*b.ravel()),
                         mode,idx,out,err,pick,w,paths)
    c=dict(zip(NAMES,w))
    length=c['restarts']
    require(0<=pick[0]<length<=544 and c['evals']==length+c['steps'],'work')
    offers=[out[30*i:30*i+30] for i in range(length)]
    require(all(sorted(z)==list(range(30)) for z in offers),'permutation')
    return dict(mode=mode,offers=offers,errors=err[:length],center=pick[0],
                work=dict(c,proved=[paths[2*j:2*j+2] for j in range(c['nroutes'])],
                          singles=30,synthetic_votes=1024*length))


def score(offers,m,s,a):
    q=np.array(offers)
    if m==2:
        q[:,:12]+=30
    u=s[q[:,0]]
    for j in range(1,30):
        u=u+s[q[:,j]]
    for k in range(0,24,6):
        for j in range(0,6,2):
            l,r=q[:,k+j],q[:,k+(j+5)%6]
            t,v=q[:,k+6+j],q[:,k+7+j]
            u+=.5*(a[l,t]+a[l,v]+a[r,t]+a[r,v])
    return u


def pick(x,y,group,par,selector,extra=None):
    mode=group['mode']
    rows=group['offers']
    loss=np.array(group['errors'])
    opt=np.flatnonzero(loss==loss.min())
    if not mode:
        return [0,rows[0]],dict(index=0,error=0)
    if selector in ('center','first'):
        i=group['center'] if selector=='center' else int(opt[0])
        return [mode,rows[i]],dict(index=i,error=int(loss[i]))
    m,s,a=guide.affinity(x,y,par,selector)
    require(mode==m,'timing')
    val=score(rows,m,s,a)
    if extra is not None:
        val=extra(val,rows,m)
    i=int(opt[val[opt].argmax()])
    p=rows[i]
    target=guide.target(p,m,s,a)
    return [m,p],dict(index=i,error=int(loss[i]),target=target,ranking=signature(val),
                      value=float(val[i]),weights=signature(s,a),prior=signature(*par))


def release(x,y,group,par,selector,extra=None):
    spec,w=pick(x,y,group,par,selector,extra)
    return dict(emit(spec),work=w,prefix=digest(canonical([x,y])))
