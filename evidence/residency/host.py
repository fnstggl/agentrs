"""Private preview sessions with one independently drawn capacity per reset."""
from functools import lru_cache
import numpy as np


@lru_cache(None)
def draw(g):
    r=np.random.default_rng(g)
    return r.integers(4,9,size=20).tolist(),int(r.integers(2))


def device(g,k):
    w,h=draw(g)
    return {'Keep':([0,[]],0),'Invert':([0,[]],1),'Rebind':([1,[]],h),
            'Arrival':([2,w],h),'Recent':([3,w],h)}[k]


def pressures(g):
    return np.random.default_rng(g+100000).integers(16,19,size=32).tolist()


def response(spec,h,word,space):
    m,sizes=spec
    if m<2:
        return [int(i>m and v==word[i-1-m])^h for i,v in enumerate(word)]
    waiting={}
    available=space
    result=[]
    for v in word:
        found=v in waiting
        result.append(int(found)^h)
        if found:
            if m==3:
                del waiting[v]
                waiting[v]=sizes[v]
        else:
            while available<sizes[v]:
                available+=waiting.pop(next(iter(waiting)))
            waiting[v]=sizes[v]
            available-=sizes[v]
    return result


def expected(spec,h,words):
    return np.asarray([[response(spec,h,w,j) for w in words]
                       for j in (16,17,18)],np.uint8).sum(0,dtype=np.int8)


def sessions(r,shape):
    ids=r.integers(20,size=shape)
    keep=r.random(shape)
    lag=r.integers(1,7,size=shape)
    for i in range(1,shape[1]):
        mask=(lag[:,i]<=i)&(keep[:,i]<.7)
        ids[mask,i]=ids[np.flatnonzero(mask),i-lag[mask,i]]
    return ids


def goals(g):
    return sessions(np.random.default_rng(g+1000000),(256,32))
