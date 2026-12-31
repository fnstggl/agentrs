"""Independent cold induction on the visible transcript, at both budgets."""
import sys
import ctypes as ct
from functools import lru_cache
import numpy as np
from . import pair,port
from .compile import emit
from .records import CACHE,read,archive,require,digest,canonical,measure

SEARCH={'library':(17341,-1,1,2048),'random':(69533,0,1,24576),
        'anneal':(83341,1,8,3072),'rotate':(65701,2,12,2048)}
BASE=('old','lags',*SEARCH)


@lru_cache(None)
def native():
    fn=ct.CDLL(str(CACHE/'search.so')).run
    i,p=ct.c_int,ct.c_void_p
    fn.argtypes=[i,p,p,i,i,i,i,p]
    fn.restype=None
    return fn


def optimize(x,y,m):
    require(len(x)==len(y) and 2<len(x)<=32,'timing')
    for i,v in enumerate(x):
        port.check(v,i)
        require(len(y[i])==len(v) and all(t in (0,1) for t in y[i]),'reply')
    scheme=SEARCH[m]
    a,b=(np.ascontiguousarray(t[2:],np.int32) for t in (x,y))
    b^=y[0][0]
    out=np.empty((2*scheme[2],51),np.int32)
    native()(len(a),a.ctypes.data,b.ctypes.data,*scheme,out.ctypes.data)
    ix=int(out[:,49].argmin())
    row=out[ix].tolist()
    return [row[0],row[1:49]],dict(terminal=out.tolist(),rank=ix,
             cost=row[49],trials=scheme[2]*scheme[3]*2)


def lags(x,y):
    loss=[]
    count=sum(map(len,x))
    for k in (1,2):
        e=sum(int(j>=k and v==w[j-k])!=r[j] for w,r in zip(x,y,strict=True) for j,v in enumerate(w))
        loss.append(min(e,count-e))
    return loss


def infer(x,y,m):
    if m=='old':
        return [0,[]],{}
    if m=='decode':
        if x[2] in (pair.SINGLE,pair.line(1),pair.TAIL):
            return pair.solve(x,y)
        from .review.rival import solve
        return solve(x,y)
    loss=lags(x,y)
    if m=='lags' or min(loss)==0:
        return [loss.index(min(loss)),[]],dict(errors=loss)
    return optimize(x,y,m)


def release(x,y,m):
    a,work=infer(x,y,m)
    return dict(emit(a),work=work,prefix=digest(canonical([x,y])))


def roster(name):
    return BASE+(('decode','identity') if name in ('pair','one','block') else ())


def unit(t,methods):
    require(t['sha']==digest(canonical([t['x'],t['y']])),'buyer linkage')
    arms={}
    for n in (16,32):
        for m in methods:
            key=m+('-cold' if n==32 else '')
            z,c=measure(release,t['x'][:n],t['y'][:n],'decode' if m=='identity' else m)
            if m=='identity':
                other=arms[key.replace('identity','decode')]
                require(all(v==other[k] for k,v in z.items()),'replay')
            arms[key]=dict(z,cost=c)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


def run(name):
    t=read('buy-'+name)
    archive('fit-'+name,lambda g,k:unit(t[g,k],roster(name)))


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
