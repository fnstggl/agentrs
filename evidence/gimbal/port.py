"""One signed component after each motion. No installation metadata."""
from math import isfinite
import numpy as np
from .records import require

OPEN=[[0,1,2,3,4,5,6,8],[9,1,2,3,4,5,6,8]]


def order(i,w):
    require(type(i) is int and 0<=i<32 and type(w) is list and len(w)==8 and
            all(type(q) is int and 0<=q<117 for q in w) and
            (i>=2 or w==OPEN[i]),'order')


def check(x,y):
    require(type(x) is list and type(y) is list and 0<len(x)==len(y)<=32,'tape')
    for i,(w,h) in enumerate(zip(x,y,strict=True)):
        order(i,w)
        require(type(h) is list and len(h)==8 and
                all(type(q) is float and isfinite(q) for q in h),'readings')


def valid(s):
    require(type(s) is list and len(s)==4 and type(s[0]) is int and 0<=s[0]<=3,'mode')
    for j,row in enumerate(s[1:],1):
        require(type(row) is list and len(row)==(12 if j<=s[0] else 0) and
                all(type(z) is int and 0<=z<(24 if j==1 else 2) for z in row),'graph fields')


def encode(words):
    a=np.asarray(words)
    require(a.ndim==2 and a.dtype.kind=='i' and len(a)>0 and 0<a.shape[1]<=16 and
            a.min()>=0 and a.max()<117,'words')
    return a.astype(np.int64)
