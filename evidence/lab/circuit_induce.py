"""Induce local expression laws, then compile a read-once structure search.

Calibration contains settings and responses of anonymous two-port devices.
A typed grammar supplies variables, addition, multiplication, subtraction
and reciprocal. Commutativity and associativity are tested numerically,
a heuristic, not a proof of a rewrite for every possible new library.
"""
from functools import lru_cache
from itertools import combinations, permutations
from collections import Counter
import numpy as np
from .graph import Program,check

def run(expr,a,b):
    if expr=='a':return a
    if expr=='b':return b
    v=run(expr[1],a,b)
    if expr[0]=='inv':return 1./v
    w=run(expr[2],a,b)
    if expr[0]=='+':return v+w
    if expr[0]=='-':return v-w
    if expr[0]=='*':return v*w
    raise ValueError(expr)

def induce(x,y,work):
    a,b=x.T
    levels={0:['a','b']}
    for size in range(1,6):
        layer=levels[size]=[]
        for f in levels[size-1]:layer.append(('inv',f))
        for left in range(size):
            for f in levels[left]:
                for g in levels[size-left-1]:
                    for op in ('+','-','*'):
                        if op=='-' or str(f)<=str(g):layer.append((op,f,g))
        for e in layer:
            work['tried']+=1
            with np.errstate(all='ignore'):v=run(e,a,b)
            if np.all(np.isfinite(v)) and np.max(abs(v-y))<1e-10:
                c=a*1.271+2
                check(np.allclose(v,run(e,b,a)))
                check(np.allclose(run(e,v,c),run(e,a,run(e,b,c))))
                return e
            work['rejected']+=1
    raise ValueError('no candidate')

@lru_cache(None)
def shapes(n,op):
    # Unordered rooted associates with adjacent equal operators flattened.
    if n==1:return (None,)
    def partitions(left,minimum):
        if left==0:
            yield ()
            return
        for k in range(minimum,min(left,n-1)+1):
            for q in shapes(k,1-op):
                for rest in partitions(left-k,k):
                    if rest and rest[0][0]==k and repr(q)>repr(rest[0][1]):continue
                    yield ((k,q),)+rest
    return tuple((op,tuple(q for _,q in parts)) for parts in partitions(n,1))

def binary(t,it):
    if t is None:return next(it)
    op,parts=t
    stack=[binary(q,it) for q in parts]
    r=stack.pop()
    while stack:r=op,stack.pop(),r
    return r

def value(lib,t,x):
    if isinstance(t,int):return x[:,t]
    return run(lib[t[0]],value(lib,t[1],x),value(lib,t[2],x))

def relabel(t,cols):
    if isinstance(t,int):return int(cols[t])
    return t[0],relabel(t[1],cols),relabel(t[2],cols)

def catalogue(lib,d):
    # The same immutable table of unlabeled skeletons is available to cold
    # and continuing inference. Column order and observations are absent.
    x=np.vstack([np.ones(d),4*np.ones(d),1+3*np.eye(d)])
    trees=[binary(q,iter(range(d))) for op in range(2) for q in shapes(d,op)]
    m=np.stack([value(lib,t,x) for t in trees])
    return trees,(m[:,2:]-m[:,:1])/(m[:,1:2]-m[:,:1])

def normed(v):
    return (v-v[...,:1])/(v[...,1:2]-v[...,:1])

def match(partial,col,z,bank,tol,meter):
    # Keep distinct placements even when they have equal readings.
    keep=[]
    for shape,known in partial:
        meter['candidates']+=len(bank[shape])
        for i,x in enumerate(bank[shape]):
            if i not in known and abs(z-x)<=tol:
                keep.append((shape,{**known,i:col}))
    return keep

def placements(known,d):
    missing=[i for i in range(d) if i not in known]
    base=[known.get(i,-1) for i in range(d)]
    for p in permutations(sorted(set(range(d))-set(known.values()))):
        for j,i in enumerate(missing):base[i]=p[j]
        yield tuple(base)

def complete(lib,trees,d,partial,x,y,meter,limit=100000):
    # Verify on every original intervention, including nonsingletons.
    goal=normed(y)
    winners={}
    tol=2.2e-6/abs(y[1]-y[0])
    for shape,known in partial:
        for cols in placements(known,d):
            if meter['full']>=limit:
                meter['truncated']=1
                return list(winners)
            meter['full']+=1
            t=relabel(trees[shape],cols)
            if np.max(abs(normed(value(lib,t,x))-goal))<=tol:winners[t]=None
            else:meter['rejected']+=1
    return list(winners)

def symbols(lib,trees,d,catalog,x,y,work):
    partial=[(i,{}) for i in range(len(trees))]
    tol=2.2e-6/abs(y[1]-y[0])
    for row,z in zip(x,normed(y)):
        if np.sum(row==4)==1:
            partial=match(partial,int(row.argmax()),z,catalog,tol,work)
    return complete(lib,trees,d,partial,x,y,work)
