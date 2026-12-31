"""Independent simulator. Each swatch is represented as a set of enabled attributes."""
import numpy as np
from functools import lru_cache


@lru_cache(None)
def attrs(v):
    return frozenset(i for i in range(6) if v&(1<<i))


def device(g,k):
    rng=np.random.default_rng(g)
    p=rng.permutation(64).tolist()
    h=int(rng.integers(2))
    return {'Keep':([0,[]],0),'Flip':([0,[]],1),'Recode':([1,[]],h),
            'Anchor':([2,p],h),'Consensus':([3,p],h)}[k]


def report(spec,h,x):
    m,p=spec
    if m<=1:
        return [h^int(j>m and x[j-m-1]==v) for j,v in enumerate(x)]
    representative=last=None
    out=[]
    for v in x:
        current=attrs(p[v])
        join=representative is not None and len(current^representative)<=2
        out.append(int(join)^h)
        if not join:
            representative=current
        elif m==3:
            representative=(representative&last)|(last&current)|(representative&current)
        last=current
    return out


def goals(g):
    rng=np.random.default_rng(g+1000000)
    x=rng.integers(64,size=(256,56))
    u=rng.random(x.shape)
    lag=rng.integers(1,7,size=x.shape)
    for j in range(1,56):
        ix=np.nonzero((u[:,j]<.30)&(lag[:,j]<=j))[0]
        x[ix,j]=x[ix,j-lag[ix,j]]
    return x


def flags(spec,h,x):
    return np.array([report(spec,h,row) for row in x],np.uint8)
