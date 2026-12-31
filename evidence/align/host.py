"""Judging and local measurements. No optimizer code."""
import numpy as np
from bisect import bisect_left
from .port import PAIRS


def device(g,k):
    r=np.random.default_rng(g)
    p=r.integers(45,size=8).tolist()
    key=int(r.integers(1,10))
    h=1-2*int(r.integers(2))
    return {'Keep':([0,[]],1),'Flip':([0,[]],-1),'Recode':([key,[]],h),
            'Skip':([[0]*8,p],h),'Edit':([[1]*8,p],h)}[k]


def noise(g):
    a=np.random.default_rng(g+100000).integers(4,size=(32,12))
    return np.sign(2*a-3)*(np.abs(2*a-3)==3)


def goals(g):
    r=np.random.default_rng(g+200000)
    x=r.integers(10,size=(256,22))
    u=r.random(x.shape)
    for j in range(1,x.shape[1]):
        rows=u[:,j]<.20
        x[rows,j]=x[rows,j-1]
    return x


def skip(p,w):
    # Smallest possible ending position of a match of each positive length.
    ends=[]
    for k in w:
        for i in reversed(range(len(p))):
            if k in PAIRS[p[i]]:
                j=bisect_left(ends,i)
                if j==len(ends):
                    ends.append(i)
                else:
                    ends[j]=i
        yield len(ends)


def edit(p,w):
    # Unit insertion, substitution and deletion. Free start in the input.
    prev=list(range(len(p)+1))
    for k in w:
        row=[0]
        for i,r in enumerate(p):
            row.append(min(row[-1]+1,prev[i+1]+1,prev[i]+int(k not in PAIRS[r])))
        prev=row
        yield len(p)-row[-1]


def report(spec,sign,w):
    c,p=spec
    if not p:
        return [sign*int(a==c) for a in w]
    if len(set(c))!=1:
        raise ValueError('no mixed deployment in the reference source')
    return [sign*a for a in (skip if c[0]==0 else edit)(p,w)]


def gold(spec,sign,x):
    return np.array([report(spec,sign,w) for w in x],np.int16)
