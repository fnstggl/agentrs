"""Each page lists a root and six columns of four public destinations."""
import numpy as np
from .records import require

IDENTITY=list(range(4))*6


def info(i):
    return [[i]+IDENTITY for _ in range(2)]


def pulse():
    return [[0]+[2]*24,[0]+IDENTITY]


def page(v):
    require(type(v) is list and len(v)==25 and
            all(type(c) is int and 0<=c<4 for c in v),'page')


def order(i,v):
    require(type(i) is int and 0<=i<32 and type(v) is list and
            len(v)==2 and (i>1 or v==info(i)),'order')
    for q in v:
        page(q)


def check(x,y):
    require(type(x) is type(y) is list and len(x)==len(y)<=32,'history')
    for i,(w,v) in enumerate(zip(x,y)):
        order(i,w)
        require(type(v) is list and len(v)==2 and
                all(type(c) is int and 0<=c<4 for c in v),'two outputs')


def valid(spec):
    require(type(spec) is list and len(spec)==2,'spec')
    thread,word=spec
    if type(thread) is int and thread==-1:
        require(type(word) is list and not word,'constant')
        return
    require(type(thread) is int and thread in (0,1) and type(word) is list and
            len(word) in (0,1,18) and (len(word)==18 or not thread)
            and all(type(c) is int and 0<=c<6 for c in word),'references')


def stream(raw):
    v=np.asarray(raw)
    require(v.ndim==3 and v.shape[2]==25 and v.dtype.kind=='i'
            and v.min()>=0 and v.max()<4,'address')
    codes=v[:,:,1:].reshape(len(v),-1,6,4)@np.array([1,4,16,64])
    return np.concatenate([codes,v[:,:,:1]],axis=2).reshape(len(v),-1)


def paid(x):
    both=np.repeat(np.asarray(x),2,axis=0)
    both[1::2,:,0]=(both[1::2,:,0]+1)%4
    return stream(both)
