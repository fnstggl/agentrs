"""Compare free-running error, observed boundaries and certified short comparisons."""
import sys
from functools import lru_cache
import ctypes as ct
import numpy as np
from .records import read,archive,require,canonical,digest,measure,CACHE
from .compile import emit
from .port import word

SEARCH={'library':(82915,-1,1,2048),'random':(22561,0,1,24576),
        'exchange':(843159,1,6,4096),'forced':(843159,2,6,4096),'local':(843159,3,6,4096)}
BASE=('old','lags',*SEARCH)


@lru_cache(None)
def native():
    fn=ct.CDLL(str(CACHE/'search.so')).optimize
    i,p=ct.c_int,ct.c_void_p
    fn.argtypes=[i,p,p,i,i,i,i,p]
    fn.restype=None
    return fn


def lag_errors(x,y):
    loss=[]
    a=np.asarray(x)
    for lag in (1,2):
        flag=np.zeros_like(a)
        flag[:,lag:]=a[:,lag:]==a[:,:-lag]
        v=int(np.count_nonzero(flag!=y))
        loss.append(min(v,a.size-v))
    return loss


def infer(x,y,name):
    require(0<len(x)==len(y)<=32,'orders')
    for i,v in enumerate(x):
        word(v,i)
        require(len(y[i])==32 and all(type(t) is int and 0<=t<=1 for t in y[i]),'answer')
    if name in ('challenge','identity'):
        from .review.rival import solve,next_edge
        next_edge.cache_clear()
        return solve(x,y)
    if name=='old':
        return [0,[]],{}
    loss=lag_errors(x,y)
    if name=='lags' or min(loss)==0:
        return [loss.index(min(loss)),[]],dict(errors=loss)
    a=np.ascontiguousarray(x,np.int32)
    b=np.ascontiguousarray(y,np.int32)^int(y[0][0])
    args=SEARCH[name]
    bank=np.empty((8*args[2],69),np.int32)
    native()(len(x),a.ctypes.data,b.ctypes.data,*args,bank.ctypes.data)
    require(np.all(np.sort(bank[:,1:65],axis=1)==np.arange(64)),'permutations')
    index=int(bank[:,65].argmin())
    m,*p=bank[index,:65].tolist()
    return [m,p],dict(errors=loss,terminal=bank.tolist(),rank=index,
                      proposed=args[2]*args[3]*2,reranked=len(bank))


def release(x,y,m):
    spec,work=infer(x,y,m)
    return dict(emit(spec),work=work,prefix=digest(canonical([x,y])))


def unit(t,methods):
    require(t['sha']==digest(canonical([t['x'],t['y']])),'buyer')
    arms={}
    for n,suffix in ((16,''),(32,'-cold')):
        for m in methods:
            z,c=measure(release,t['x'][:n],t['y'][:n],m)
            if m=='identity':
                require(all(arms['challenge'+suffix][k]==v for k,v in z.items()),'replay')
            arms[m+suffix]=dict(z,cost=c)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


def run(name):
    t=read('buy-'+name)
    methods=BASE+(('challenge','identity') if name=='active' else ())
    archive('fit-'+name,lambda g,k:unit(t[g,k],methods))


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
