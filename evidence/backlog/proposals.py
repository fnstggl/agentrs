"""Fit bounded programs using public prefixes. Score them on separate paid words."""
from functools import lru_cache
from itertools import product
import ctypes as ct
import numpy as np
from .records import CACHE,require,measure,digest
from . import practice


def rules(m):
    return list(product(*([0,j+2,j+3] if j<m-1 else [0,j+2] for j in range(m))))


@lru_cache(None)
def library():
    lib=ct.CDLL(str(CACHE/'offers.so'))
    i,p=ct.c_int,ct.c_void_p
    lib.propose.argtypes=[i,i,i,p,p,p]
    lib.propose.restype=None
    lib.credit.argtypes=[i,p,p,p,p]
    lib.credit.restype=None
    return lib


def data(x,y):
    a=np.ascontiguousarray(x,np.int32)
    b=np.ascontiguousarray(y,np.int32)
    require(a.shape==b.shape and a.ndim==3 and a.shape[2]==12 and 0<a.shape[1]<=32
              and a.min()>=0 and a.max()<28 and np.all(abs(b)==1),'observations')
    return a,b


def offer(x,y,m):
    require(m in (2,3),'width')
    a,b=data(x,y)
    out=np.empty((len(x),len(rules(m)),33),dtype=np.float64)
    library().propose(m,a.shape[1],len(a),a.ctypes.data,b.ctypes.data,out.ctypes.data)
    require(np.isfinite(out).all() and (abs(out[:,:,:14])<=2).all(),'offers')
    return out


def reward(x,y,bank):
    a,b=data(x,y)
    require(a.shape[1]==8 and bank.shape==(len(x),6,33) and
            bank.dtype==np.float64 and bank.flags.c_contiguous,'credit')
    out=np.empty((len(x),6))
    library().credit(len(a),a.ctypes.data,b.ctypes.data,bank.ctypes.data,out.ctypes.data)
    return out


def batch(group,j):
    (x,y,more),c=measure(practice.begin,group,j)
    bank,proposal=measure(offer,x,y,2)
    seal=digest(bank.tobytes())
    (u,v),read=measure(more)
    target,score=measure(reward,u,v,bank)
    require(digest(bank.tobytes())==seal,'post-purchase change')
    n=len(x)*(x.shape[1]+8)
    info=dict(block=j,installations=len(x),orders=n,moves=n*14,replies=n*12,
           observations=digest(x.tobytes()+y.tobytes()),frozen=seal,
           feedback=digest(u.tobytes()+v.tobytes()),credit=digest(target.tobytes()),
           times=dict(first=c,proposal=proposal,read=read,score=score))
    return bank[:,:,14:32].copy(),target,info
