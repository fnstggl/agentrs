"""Local editing simulator with explicit sets of inferred comparisons."""
from functools import lru_cache
import numpy as np
from .port import PAIRS


@lru_cache(None)
def draw(g):
    r=np.random.default_rng(g)
    return r.permutation(30).tolist(),int(r.integers(2))


def device(g,k):
    p,h=draw(g)
    return {'Keep':([0,[]],0),'Invert':([0,[]],1),'Rebind':([1,[]],h),
            'Protect':([2,p],h),'Promote':([3,p],h)}[k]


def noise(g):
    return (np.random.default_rng(g+100000).random((32,24))<.1).astype(np.uint8)


def labels(spec,h,word):
    m,p=spec
    if m<2:
        return [int(i>m and w==word[i-m-1])^h for i,w in enumerate(word)]
    before=set()
    bits=[]
    for key in word:
        a,b=PAIRS[p[key]]
        conflict=(b,a) in before
        bits.append(int(conflict)^h)
        if conflict:
            if m==2:
                continue
            before={e for e in before if e[1]!=a}
        if (a,b) not in before:
            left=[a]+[u for u,v in before if v==a]
            right=[b]+[v for u,v in before if u==b]
            before.update((u,v) for u in left for v in right)
    return bits


def goals(g):
    r=np.random.default_rng(g+1000000)
    x=r.integers(30,size=(256,36))
    p=r.random(x.shape)
    lag=r.integers(1,9,size=x.shape)
    for j in range(1,36):
        mask=(p[:,j]<.2)&(lag[:,j]<=j)
        x[mask,j]=x[np.flatnonzero(mask),j-lag[mask,j]]
    return x


def goal_bits(spec,h,x):
    return np.array([labels(spec,h,w) for w in x],np.uint8)
