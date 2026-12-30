"""Strong fixed reusable library. No target-side synthesis of missing operations."""
from ctypes import CDLL,c_int
from pathlib import Path
import numpy as np
from .relay import shortcut,traces


def ptr(kind):
    return np.ctypeslib.ndpointer(dtype=kind,flags='C_CONTIGUOUS')


def library(bank,data):
    if shortcut(data):
        return 0,dict(shortcut=1)
    best=CDLL(str(Path(__file__).with_name('relay_library.so'))).best
    best.restype=None
    best.argtypes=[ptr(np.int32),c_int,ptr(np.uint8),c_int,ptr(np.uint8),c_int,
                   ptr(np.uint8),c_int,ptr(np.int64)]
    out=np.zeros(6,dtype=np.int64)
    seq=list(traces(data))
    x=np.ascontiguousarray(bank.signals[[j for j,_ in seq]])
    y=np.asarray([v for _,v in seq],np.uint8)
    allowed=np.array(sorted(bank.frozen),np.uint8)
    best(bank.triples,len(bank.triples),x,x.shape[1],y,len(y),allowed,len(allowed),out)
    i,m,e,n,r,t=out.tolist()
    return bank.make(i,m),dict(error=e,steps=n,evaluated=r,tied=t,
                                candidates=len(bank.triples)*len(allowed))


def universal(data):
    from itertools import combinations
    from .relay import table,Search
    if shortcut(data):
        return 0,dict(shortcut=1)
    fn=CDLL(str(Path(__file__).with_name('relay_library.so'))).complete
    fn.restype=c_int
    fn.argtypes=[ptr(np.uint8),ptr(np.uint8),c_int,ptr(np.uint8),c_int,
                 ptr(np.int32),c_int,ptr(np.int64)]
    masks=np.array([m for m in range(0,256,2) if all(
        any(((m>>j)^(m>>(j^s)))&1 for j in range(8))
        for s in (1,2,4))],np.uint8)
    pins=list(combinations(range(8),3))
    obs=dict(traces(data))
    x=np.array(list(obs),np.uint8)
    y=np.array(list(obs.values()),np.uint8)
    if len(obs)>256:
        raise ValueError('context out of range')
    stats=np.zeros(2,np.int64)
    out=np.empty((16384,7),np.int32)
    n=fn(x,y,len(x),masks,len(masks),out,len(out),stats)
    if n>len(out):
        out=np.empty((n,7),np.int32)
        if fn(x,y,len(x),masks,len(masks),out,n,stats)!=n:
            raise ValueError('unstable enumeration')
    def part(j,m):
        return -1-j if j<0 else [m,*pins[j]]
    options={}
    for a,b,c,m,h,one,zero in out[:n].tolist():
        free=255^(one|zero)
        sub=free
        while True:
            g=[one|sub,part(a,m),part(b,h),c]
            options.setdefault(table(g),g)
            if not sub:
                break
            sub=(sub-1)&free
    # Same semantic ranking as the learner, no access to its prior.
    from types import SimpleNamespace
    from collections import Counter
    s=SimpleNamespace(seen=obs,work=Counter())
    return Search.pick(s,options),dict(wirings=int(stats[0]),tests=int(stats[1]),
                                       consistent=n,functions=len(options))
