"""Only committed orders and displayed bits cross the public boundary."""
import numpy as np
from .records import require

OPEN=[[0,0,0,0],[1,16,17,0]]


def order(i,w):
    require(type(i) is int and 0<=i<32 and type(w) is list and len(w)==4 and
            all(type(u) is int and 0<=u<=255 for u in w) and (i>=2 or w==OPEN[i]),'order')


def check(x,y):
    require(type(x) is list and type(y) is list and 1<=len(x)==len(y)<=32,'prefix')
    for j,(w,a) in enumerate(zip(x,y,strict=True)):
        order(j,w)
        require(type(a) is list and len(a)==4 and
                all(type(t) is int and t in (0,1) for t in a),'lights')


def valid(s):
    require(type(s) is list and len(s)==3,'structure')
    b,c,h=s
    require(type(b) is int and type(c) is int and type(h) is list,'fields')
    if b:
        require(1<=b<=15 and c==0 and h==[],'divider')
    else:
        require(0<=c<=16 and 1<=len(h)<=8 and h[0]==[0,0],'home')
        lo=-1
        for pair in h:
            require(type(pair) is list and len(pair)==2 and type(pair[0]) is int and
                    type(pair[1]) is int and lo<pair[0]<256 and pair[1] in (0,1),'handle')
            lo=pair[0]


def encode(words):
    z=np.asarray(words)
    require(z.ndim==2 and z.dtype.kind=='i' and len(z)>0 and 0<z.shape[1]<=12
            and z.min()>=0 and z.max()<256,'positions')
    return z.astype(np.int64)
