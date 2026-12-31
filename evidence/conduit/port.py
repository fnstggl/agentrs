"""Public input only. No device, key or generator argument."""
import numpy as np
from lab.graph import check

FULL=(1<<30)-1
OPEN=[[0]*8,[1<<i for i in range(8)]]


def validate(word):
    check(type(word) is list and len(word)==8)
    check(all(type(x) is int and 0<=x<=FULL for x in word))


def encode(x):
    a=np.asarray(x)
    check(a.ndim==2 and a.dtype.kind in 'iu' and a.size and a.min()>=0 and a.max()<=FULL)
    return ((a.astype(np.int64)[...,None]>>np.arange(0,30,10))&1023).reshape(len(a),-1)


def columns(x):
    a=np.asarray(x,dtype=np.int64)
    b=np.zeros_like(a)
    b[:,1:]=a[:,:-1]
    return ((np.stack([a,b],axis=2)[...,None]>>np.arange(30))&1).reshape(-1,60)
