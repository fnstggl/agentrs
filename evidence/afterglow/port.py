"""Two public tokens per command. No installation metadata."""
from math import isfinite
import numpy as np
from .records import require

OPEN=[[31]*6,[31]*5+[1023]]


def order(i,w):
    require(type(i) is int and 0<=i<32 and type(w) is list and len(w)==6 and
            all(type(q) is int and 0<=q<8192 for q in w) and
            (i>=2 or w==OPEN[i]),'order')


def check(x,y):
    require(type(x) is list and type(y) is list and 0<len(x)==len(y)<=32,'tape')
    for i,(w,h) in enumerate(zip(x,y,strict=True)):
        order(i,w)
        require(type(h) is list and len(h)==6 and
                all(type(q) is float and isfinite(q) for q in h),'readings')


def valid(s):
    require(type(s) is list and len(s)==3 and type(s[0]) is int and 0<=s[0]<=3 and
            type(s[1]) is list and len(s[1])==(0,1,8,8)[s[0]] and
            type(s[2]) is list and len(s[2])==(5 if s[0]==3 else 0),'scheme')
    for r in s[1]:
        require(type(r) is list and len(r)==(5 if s[0]==1 else 10) and
                all(type(v) is int for v in r) and sorted(r[:5])==list(range(5)) and
                all(1<=a<=3 for a in r[5:]),'row')
    require(all(type(a) is int and 0<=a<5 and a!=j for j,a in enumerate(s[2])),'tap')


def encode(words):
    a=np.asarray(words)
    require(a.dtype.kind=='i' and a.ndim==2 and len(a)>0 and 1<=a.shape[1]<=16 and
            (a>=0).all() and (a<8192).all(),'words')
    return np.stack((a//32,256+a%32),axis=-1).reshape(len(a),-1).astype(np.int64)
