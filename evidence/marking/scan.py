"""Exact pooled family search. The only observations are the legal input and mark arrays."""
import ctypes as C
from functools import lru_cache
import numpy as np
from .port import check
from .records import require,digest,CACHE

LIMIT=262144
U=C.c_uint64


@lru_cache(None)
def library():
    f=C.CDLL(str(CACHE/'scan.so')).marking_scan
    f.restype=C.c_int
    f.argtypes=[C.c_int,C.POINTER(C.c_uint16),C.POINTER(C.c_uint8),
                C.POINTER(U),C.POINTER(U),C.POINTER(U),C.c_int]
    return f


def decode(q):
    return (int(q)>>36,*[(int(q)>>(4*i))&15 for i in reversed(range(9))])


def scan(x,y):
    check(x,y)
    require(len(x)>=2,'two openings')
    sign=y[0][0]
    a=np.asarray(x,dtype=np.uint16)
    z=np.asarray(y,dtype=np.uint8)^sign
    columns=(a[:,:,None]>>np.arange(12))&1
    costs=np.sum(columns!=z[:,:,None],axis=(0,1))
    stat=np.flatnonzero(costs==0)
    require(not z[0].any() and z[1].min()==z[1].max(),'initial readings')
    hist=(U*24)()
    first=U()
    if z[1,0]:
        require(len(stat)>0,'no static')
        samples=np.asarray(stat,dtype='<u8')
        n=len(samples)
        first.value=int(stat[0])
    else:
        samples=np.empty(LIMIT,dtype='<u8')
        n=library()(len(x),a.ctypes.data_as(C.POINTER(C.c_uint16)),z.ctypes.data_as(C.POINTER(C.c_uint8)),
                    hist,C.byref(first),samples.ctypes.data_as(C.POINTER(U)),LIMIT)
        require(n>0 and sum(hist)==n,'exhaustive fit')
        samples=samples[:n]
    h=list(hist)
    log=dict(flip=sign,static=stat.tolist(),columns=costs.tolist(),counts=[sum(h[:12]),sum(h[12:])],
             by_end=h,n=n,complete=n<=LIMIT,minimum=first.value,seal=digest(samples.tobytes()))
    return samples,log
