"""One five-tick reset job and one segment reading. No observation during movement."""
import numpy as np
from .records import require

BASE=[1,-1,1,-1,1,-1,0]
OPEN=[[0]*5+[p] for p in (0,9)]


def order(i,w):
    require(type(i) is int and 0<=i<32 and type(w) is list and len(w)==6 and
            all(type(c) is int and 0<=c<8 for c in w[:5]) and
            type(w[5]) is int and 0<=w[5]<13 and (i>=2 or w==OPEN[i]),'order')


def check(x,y):
    require(type(x) is list and type(y) is list and 0<len(x)==len(y)<=32,'tape')
    for i,(w,r) in enumerate(zip(x,y,strict=True)):
        order(i,w)
        require(type(r) is int and 0<=r<7,'reading')


def valid(s):
    require(type(s) is list and len(s)==2 and type(s[0]) is int and 0<=s[0]<3 and
            type(s[1]) is list and len(s[1])==6,'structure')
    for row in s[1]:
        require(type(row) is list and len(row)==7 and
                all(type(j) is int and -1<=j<=1 for j in row),'motion')


def encode(words):
    a=np.asarray(words)
    require(a.dtype.kind=='i' and a.ndim==2 and a.shape[1]>=2 and
            (a>=0).all() and (a[:,:-1]<8).all() and (a[:,-1]<13).all(),'inputs')
    v=a[:,:-1].astype(np.int64)
    v[:,-1]+=8*a[:,-1]
    return v
