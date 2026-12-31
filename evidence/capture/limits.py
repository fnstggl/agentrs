"""Finite diagnostics on reference computations, never used for fitting."""
from itertools import combinations
import json
import numpy as np
from lab.capture import build,expression
from lab.rollup import check,predict
from .host import opening,port,witness,KINDS


def rows():
    return (np.indices([7]*6,dtype=np.int16).reshape(6,-1).T-3).copy()


def step(signals,kind,u,v):
    a,b,x,y = signals
    if kind=='guard':
        return np.where(a>v,x,u),np.where(b>u,y,v)
    check(kind=='copy')
    return np.where(a>0,x,v),np.where(b>0,y,u)


def representatives(u,v,a,b):
    # Values in -6..6, only binary payloads in this diagnostic.
    check(min(u.min(),v.min())>=-6 and max(u.max(),v.max())<=6)
    mask = ((a>0)&(u<v)).astype(np.int32)+2*((b>0)&(v<u))
    codes = ((u+6)*13+v+6)*4+mask
    _,indices = np.unique(codes,return_index=True)
    result = []
    for i in indices:
        result.append((int(u[i]),int(v[i]),int(mask[i]),int(i)))
    return result


def reveal(signals,kind,reps):
    cache = {}
    def later(u,v):
        if (u,v) not in cache:
            cache[u,v] = np.maximum(*step(signals,kind,u,v))
        return cache[u,v]
    checked = 0
    for (u,v,m,i),(p,q,n,j) in combinations(reps,2):
        if max(u,v)!=max(p,q):
            continue
        if not (((m|n)&1 and u!=p) or ((m|n)&2 and v!=q)):
            continue
        checked += 1
        z = np.flatnonzero(later(u,v)!=later(p,q))
        if len(z):
            return checked,len(cache),[i,j,int(z[0])]
    return checked,len(cache),None


def verify(g,k,tree,sign,pair,offset):
    ask = port(g,k)
    logs = [opening(0),opening(1),*pair]
    y = np.array([ask(q) for q in logs])
    check(np.array_equal(y,sign*predict(build(tree).dump(),logs)))
    check(y[2,offset]!=y[3,offset] and (offset!=1 or y[2,0]==y[3,0]))
    return dict(probes=pair,replies=y.tolist(),lots=len(logs))


def assess(g,k,x):
    tree,sign = witness(g,k)
    signals = [expression(rule[i],x[:,None,:])[:,0] for i in (0,2) for rule in tree]
    u,v = step(signals,k,0,0)
    reps = representatives(u,v,*signals[:2])
    a,b = u,v
    for _ in range(7):
        a,b = step((0,0,0,0),k,a,b)
    last = np.maximum(a,b)
    where = np.flatnonzero(last)
    long = delayed = None
    if len(where):
        pair = [[[0]*6]*8,[x[where[0]].tolist()]+[[0]*6]*7]
        long = verify(g,k,tree,sign,pair,7)
    checked,states,found = reveal(signals,k,reps)
    if found is not None:
        i,j,r = found
        pair = [[x[t].tolist(),x[r].tolist()]+[[0]*6]*6 for t in (i,j)]
        delayed = verify(g,k,tree,sign,pair,1)
    return dict(g=g,law=k,rows=len(x),representatives=len(reps),pairs=checked,
                draws=states*len(x),nonzero=len(where),long=long,masked=delayed)


if __name__=='__main__':
    x = rows()
    print(json.dumps([assess(g,k,x) for g in range(16) for k in KINDS[3:]],
                     sort_keys=True,separators=(',',':')))
