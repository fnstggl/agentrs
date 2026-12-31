"""Paired command and palette tokens for a scope-bounded renderer."""
import numpy as np
from lab.graph import check

OPEN=[[[49,m] for m in [0,1,2,4,8,16,32,64]],[[j,0] for j in range(8)]]


def validate(word):
    check(type(word) is list and len(word)==8)
    depth=0
    for entry in word:
        check(type(entry) is list and len(entry)==2)
        op,p=entry
        check(type(op) is type(p) is int and 0<=op<50 and 0<=p<256)
        depth+=int(24<=op<48)-int(op==48)
        check(0<=depth<=5)


def encode(x):
    a=np.asarray(x)
    check(a.ndim==3 and a.shape[2]==2 and a.dtype.kind in 'iu'
          and a.size and a.min()>=0 and a[:,:,0].max()<50 and a[:,:,1].max()<256)
    d=depth(a)
    check(d.min()>=0 and d.max()<=5)
    return a.astype(np.int64).reshape(len(a),-1)


def depth(x):
    t=np.asarray(x)[:,:,0]
    return np.cumsum(((t>=24)&(t<48)).astype(int)-(t==48),axis=1)
