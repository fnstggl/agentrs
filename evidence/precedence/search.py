"""Single-thread native candidate scoring. Host functions are never called."""
from functools import lru_cache
import ctypes as ct
import numpy as np
from .records import require,CACHE
from .port import spec_ok


@lru_cache(None)
def native():
    lib=ct.CDLL(str(CACHE/'search.so'))
    i,p=ct.c_int,ct.c_void_p
    lib.fit_layout.argtypes=[i,p,p,i,i,i,i,p,p]
    lib.fit_layout.restype=None
    lib.simulate.argtypes=[i,p,p,p,i,p]
    lib.simulate.restype=i
    return lib


def inputs(x,y):
    x,y=(np.ascontiguousarray(t,dtype=np.int32) for t in (x,y))
    require(x.shape==y.shape==(len(x),24) and 1<=len(x)<=32 and x.min()>=0
            and x.max()<30 and y.min()>=0 and y.max()<=1,'prefix')
    return x,y


def simulate(spec,x):
    spec_ok(spec)
    m,p=spec
    require(m in (2,3),'policy')
    x,y=inputs(x,np.zeros_like(x))
    q=np.asarray(p,np.int32)
    z=np.zeros_like(y)
    v=native().simulate(len(x),x.ctypes.data,y.ctypes.data,q.ctypes.data,m,z.ctypes.data)
    require(v==z.sum(),'native score')
    return z


def solve(x,y,seed,scheme,restarts,steps,initial=None):
    x,y=inputs(x,y)
    address=None
    if initial is not None:
        start=np.ascontiguousarray(initial,np.int32)
        require(start.shape==(2,restarts,30) and np.all(np.sort(start,axis=2)==np.arange(30)),
                'initial layout')
        address=start.ctypes.data
    out=np.empty((2*restarts,33),np.int32)
    native().fit_layout(len(x),x.ctypes.data,y.ctypes.data,seed,scheme,restarts,steps,
                        address,out.ctypes.data)
    require(np.all(np.sort(out[:,1:31],axis=1)==np.arange(30)),'permutation')
    return out
