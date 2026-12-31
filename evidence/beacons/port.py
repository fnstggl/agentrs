"""Check purchased inputs and causal prediction streams."""
import numpy as np
from council.records import require

OPEN=[[1]*12,[3]*12]


def order(x,n):
    require(type(x) is list and len(x)==12 and all(type(j) is int and 0<=j<20 for j in x)
            and type(n) is int and 0<=n<32 and (n>=2 or x==OPEN[n]),'order')


def history(x,y):
    require(type(x) is type(y) is list and len(x)==len(y)<=32,'prefix')
    for n,(w,u) in enumerate(zip(x,y)):
        order(w,n)
        require(type(u) is list and len(u)==12 and all(type(i) is int and i in (-1,1)
                    for i in u),'reply')


def stream(x,y):
    a,b=np.asarray(x),np.asarray(y)
    require(a.shape==b.shape and a.ndim==2 and a.dtype.kind==b.dtype.kind=='i'
            and ((0<=a)&(a<20)).all() and (abs(b)==1).all(),'input stream')
    return np.stack((a,20+(b>0)),axis=2).reshape(len(a),-1)


def check(s):
    require(type(s) is list and len(s)==2 and type(s[0]) is int and type(s[1]) is list,'spec')
    key,rows=s
    if key!=-1:
        require(0<=key<=10 and not rows,'control')
    else:
        require(len(rows)==10,'width')
        for j,v in enumerate(rows):
            require(type(v) is list and len(v)==3 and all(type(t) is int for t in v),'row')
            a,b,c=v
            require(0<=a<10 and 0<=b<10 and len({a,b,j})==3 and -4<=c<=4,'arcs')
