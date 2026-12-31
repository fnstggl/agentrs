"""Only public requests and completed replies cross the boundary."""
import numpy as np
from council.records import require

OPEN=[[1]*12,[0]*12]


def order(w,i):
    require(type(w) is list and len(w)==12 and type(i) is int and 0<=i<32
           and all(type(a) is int and 0<=a<28 for a in w)
           and (i>=2 or w==OPEN[i]),'order')


def history(x,y):
    require(type(x) is type(y) is list and len(x)==len(y)<=32,'prefix')
    for i,(w,r) in enumerate(zip(x,y)):
        order(w,i)
        require(type(r) is list and len(r)==12 and all(type(a) is int and a in (-1,1)
                 for a in r),'reply')


def stream(x,y):
    a,b=np.asarray(x),np.asarray(y)
    require(a.shape==b.shape and a.ndim==2 and a.dtype.kind==b.dtype.kind=='i' and
            ((0<=a)&(a<28)).all() and (abs(b)==1).all(),'stream')
    return np.stack((a,28+(b>0)),axis=2).reshape(len(a),-1)


def vector(v,n,l,u):
    return type(v) is list and len(v)==n and all(type(a) is int and l<=a<=u for a in v)


def check(spec):
    require(type(spec) is list and len(spec)==4 and type(spec[0]) is int,'graph')
    k,g,w,r=spec
    if k!=-1:
        require(0<=k<14 and g==w==r==[],'control')
    else:
        require(vector(g,14,-2,2) and vector(r,3,-4,4) and sum(map(abs,r))<=4
                and type(w) is list and len(w)==2 and all(vector(v,3,0,4) for v in w),'dataflow')
