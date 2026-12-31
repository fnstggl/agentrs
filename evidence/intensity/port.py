"""Public sensor contract, encoding and two-feature recalibration."""
import numpy as np
from lab.graph import check

OPEN=[[0]*8,[0]*7+[4096]]
BASE=[[0,0,[4]*12],[0,0,[4,-4]*6]]


def word(x):
    check(type(x) is list and len(x)==8)
    check(all(type(v) is int and 0<=v<=4096 for v in x))


def price(n):
    return dict(resets=n,payloads=16*n,settings=96*n,requests=n,readings=8*n,moves=18*n)


def sensors(x):
    w=np.asarray(x)
    check(w.ndim==2 and w.dtype.kind=='i' and w.min()>=0 and w.max()<=4096)
    return (((w[...,None]-1)>>np.arange(12)&1)*2-1)*(w[...,None]!=0)


def pack(x):
    w=np.asarray(x)
    check(w.ndim==2 and w.dtype.kind=='i' and w.min()>=0 and w.max()<=4096)
    return np.stack((np.where(w,(w-1)%64+1,0),
                     np.where(w,(w-1)//64+66,65)),axis=2).reshape(len(w),-1)


def unpack(value):
    check(value.dtype.kind=='i' and value.min()>=0)
    z=np.stack((value%40000,value//40000),axis=-1)
    check(z.max()<=36864)
    return z


def refit(f,y):
    x=f.reshape(-1,2)
    check(x.shape[0]==np.size(y) and np.isfinite(y).all())
    a=np.column_stack([np.ones(len(x)),x])
    h=np.linalg.lstsq(a,np.ravel(y),rcond=None)[0]
    err=a@h-np.ravel(y)
    return dict(h=h.tolist(),sse=float(err@err),rows=len(x))
