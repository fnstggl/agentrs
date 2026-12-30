"""Recover shared scalar coordinates from multiple partially observed ports.
No circuit simulator or topological description appears here.
"""
from itertools import combinations,permutations,product
from collections import Counter
from functools import lru_cache
import numpy as np
from .circuit_induce import shapes,binary,relabel,value
from .circuit_search import canonical
from .graph import Program,check

def features(x,p):
    return np.stack([np.prod(x[:,s],axis=1) for s in combinations(range(x.shape[1]),p)],1)

@lru_cache(None)
def subsets(n):
    return ((np.arange(1,2**n)[:,None]>>np.arange(n))&1).astype(float)

def recover(x,channel,y,work,maxout=8192):
    # Search increasing degree in a supplied language of ratios of sums of
    # square-free monomials. A denominator is shared across observed channels.
    n=x.shape[1]
    check(n<=5)
    channels=sorted(set(channel))
    check(channels==list(range(len(channels))))
    out=[]
    for degree in range(n):
        den,num=features(x,degree),features(x,degree+1)
        dm,nm=subsets(den.shape[1]),subsets(num.shape[1])
        left,right=(den@dm.T)*y[:,None],num@nm.T
        work['terms']+=left.size+right.size
        states={i:[] for i in range(len(dm))}
        # One row indexes the compatible sums. Reject when any other paid row disagrees.
        for c in channels:
            rows=np.flatnonzero(channel==c)
            a,b=left[rows],right[rows]
            order=np.argsort(b[0])
            key=b[0,order]
            lo=np.searchsorted(key,a[0]-1e-7)
            hi=np.searchsorted(key,a[0]+1e-7)
            for i in list(states):
                ids=order[lo[i]:hi[i]]
                work['tests']+=len(ids)
                # Raw meter tolerance. Development uses rounded high-precision values.
                ok=ids[np.max(abs(b[:,ids]-a[:,i,None]),axis=0)<=1e-7]
                work['rejects']+=len(ids)-len(ok)
                if len(ok):states[i].append(ok)
                else:del states[i]
        for i,choices in states.items():
            for which in product(*choices):
                out.append((degree,tuple(map(int,dm[i])),tuple(tuple(map(int,nm[k])) for k in which)))
                if len(out)>=maxout:
                    work['censored']=1
                    return out
    return out

def numbers(model,x):
    p,d,ns=model
    return (features(x,p+1)@np.array(ns).T)/(features(x,p)@d)[:,None]

def factor(model):
    # Every numerator atom has an incidence vector over outputs. Collect
    # identical vectors. This finds the disjoint additive generators shared
    # by those outputs without preselecting their number or identities.
    p,d,ns=model
    atoms=np.asarray(ns).T
    incidence=sorted(set(tuple(map(int,row)) for row in atoms if np.any(row)))
    latent=tuple(tuple(map(int,np.all(atoms==q,axis=1))) for q in incidence)
    check(np.array_equal(np.asarray(incidence).T@np.asarray(latent),ns))
    return (p,d,latent),incidence

@lru_cache(None)
def library(n):
    return tuple(sorted({canonical(relabel(binary(t,iter(range(n))),cols)) for op in (0,1) for t in shapes(n,op) for cols in permutations(range(n))},key=repr))

def forecasts(laws,programs,x):
    # Share identical subexpressions within one batch.
    cached={}
    from .circuit_induce import run
    def one(t):
        if isinstance(t,int):return x[:,t]
        if t not in cached:
            op,l,r=t
            cached[t]=run(laws[op],one(l),one(r))
        return cached[t]
    return np.stack([one(t) for t in programs]),len(cached)*len(x)

def design(A,allowed):
    # A one-dimensional outcome has an ordering. Equal predicted meter
    # readings count as a collision. Pick the most separated split.
    v=np.sort(A[:,allowed],axis=0)
    gaps=np.diff(v,axis=0)
    c=(gaps>1e-7).sum(0)
    return int(allowed[np.lexsort((allowed,-np.ptp(v,axis=0),-c))[0]])

def assembly(model,x,raw=False):
    f=model if raw else factor(model)[0]
    return np.c_[numbers(f,x[:,:-2]),x[:,-2:]]
