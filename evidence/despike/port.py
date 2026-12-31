"""Legal interventions and grammar. No access to the experimental device."""
import numpy as np
from .records import require

OPEN=[[0]*35,[7]*35]


def levels(w,n):
    return type(w) is list and len(w)==n and all(type(a)is int and 0<=a<8 for a in w)


def order(i,w):
    require(type(i)is int and 0<=i<32 and levels(w,35) and (i>=2 or w==OPEN[i]),'order')


def check(x,y):
    require(type(x)is list and type(y)is list and 1<=len(x)==len(y)<=32,'prefix')
    for i,(w,a)in enumerate(zip(x,y,strict=True)):
        order(i,w)
        require(levels(a,4),'reading')


def valid(s):
    require(type(s)is list and len(s)in (1,3,5),'groups')
    for g in s:
        require(type(g)is list and len(g)in (1,3,5) and
                all(type(d)is int and 0<=d<32 for d in g) and sorted(g)==g,'ages')
    u=sum(s,[])
    require(len(set(u))==len(u)<=15 and sorted(s)==s,'distinct sorted')


def windows(x):
    # Columns are ages. The first legal report follows sample 31.
    a=np.asarray(x)
    require(a.ndim==2 and a.shape[1]>=32 and a.dtype.kind=='i'
            and int(a.min())>=0 and int(a.max())<=7,'levels')
    return np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(
        a,32,axis=1)[:,:,::-1].reshape(-1,32),dtype=np.uint8)


def choose_sign(z,y):
    a=np.asarray(y).ravel()
    q=z.ravel()
    require(q.shape==a.shape,'orientation')
    return int(np.count_nonzero(7-q==a)>np.count_nonzero(q==a))
