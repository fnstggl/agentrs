"""Synthesize conditional programs directly from counted set responses.
Use an index of predicted residuals, then only revise programs that remain.
"""
from functools import lru_cache
from itertools import combinations
from random import Random
import numpy as np
from .graph import Program,check

D=12
N=1<<D
BASE=(0,(),0,(),1)
@lru_cache(None)
def functions(k):
    # Every table depending on each listed input, no fixed library of named functions.
    return tuple(t for t in range(1<<(1<<k)) if all(
        any((t>>j^t>>(j^(1<<i)))&1 for j in range(1<<k)) for i in range(k)))

@lru_cache(None)
def space(g,depth):
    return [(s,t) for k in range(depth+1) for s in combinations([i for i in range(D) if i!=g],k) for t in functions(k)]

@lru_cache(None)
def choices(k):
    return np.array([[(t>>j)&1 for j in range(1<<k)] for t in functions(k)],np.int16)

def values(g,X,depth):
    # Counts for all inferred lower-level predicates under each value of the switch.
    n=X.shape[0]
    flat=X.ravel()
    groups=np.repeat(np.arange(n),X.shape[1])+n*((flat>>g)&1)
    cols=np.array([(flat>>i)&1 for i in range(D)])
    blocks=[]
    for k in range(depth+1):
        subsets=np.asarray(list(combinations([i for i in range(D) if i!=g],k)),int)
        idx=np.zeros((len(subsets),len(flat)),np.int32)
        for i in range(k):idx+=cols[subsets[:,i]]<<i
        idx+=((np.arange(len(subsets))[:,None]*2*n+groups)<<k)
        counts=np.bincount(idx.ravel(),minlength=len(subsets)*2*n*(1<<k)).reshape(len(subsets),2*n,1<<k)
        blocks.append((choices(k)@counts.astype(np.int16).transpose(0,2,1)).reshape(-1,2,n))
    return np.concatenate(blocks)

def combine(left,right,y):
    # All possible pairings via exact complement. Six 5-bit counts fit in 30 bits.
    w=1<<(5*np.arange(min(6,len(y))))
    lo=left[:,:len(w)]@w
    hi=(y-right)[:,:len(w)]@w
    order=np.argsort(lo)
    a=np.searchsorted(lo[order],hi)
    b=np.searchsorted(lo[order],hi,side='right')
    keep=np.flatnonzero(b>a)
    for j in keep:
        for i in order[a[j]:b[j]]:
            if np.array_equal(left[i]+right[j],y):yield int(i),int(j)

def search(X,Y,depth=3,guards=range(D),bill=None):
    x=np.asarray(X)
    out=[]
    for g in guards:
        rows=space(g,depth)
        v=values(g,x,depth)
        if bill is not None:
            bill['branch_counts']+=int(v.size)
            bill['pair_space']+=len(rows)**2
        for i,j in combine(v[:,0],v[:,1],np.array(Y)):
            out.append((g,*rows[i],*rows[j]))
    return out

def branch(s,t,x):
    j=sum(((x>>i)&1)<<n for n,i in enumerate(s))
    return t>>j&1

def predict(m,x):
    g,a,b,c,d=m
    return np.where((x>>g)&1,branch(c,d,x),branch(a,b,x)) if a or c else ((x>>g)&1)*(d-b)+b

def forecast(m,x):
    return np.broadcast_to(predict(m,x),x.shape).sum(-1)

def encode(model):
    g,a,b,c,d=model
    nodes=[['input']]
    def add(*args):
        nodes.append(list(args))
        return len(nodes)-1
    cache={}
    def col(i):
        if i not in cache:cache[i]=add('gather',0,[(x>>i)&1 for x in range(N)])
        return cache[i]
    def cell(s,t):
        if not s:return add('constant',t)
        v=col(s[0])
        for q,i in enumerate(s[1:],1):v=add('combine',v,add('affine',col(i),1<<q,0))
        return add('gather',v,[(t>>j)&1 for j in range(1<<len(s))])
    z=add('select',add('compare',col(g),add('constant',1)),cell(c,d),cell(a,b))
    return Program(dict(initial=[],nodes=nodes,out=z)).dump()

def deck(seed,n):
    r=Random(seed)
    return [r.sample(range(N),31) for _ in range(n)]

def exercise(seed,k):
    from .record_host import Counter,truth_after_export
    import time
    T=Counter(seed,k)
    x=deck(seed+1011000,16)
    y=list(map(T.ask,x))
    T.close()
    start=time.process_time()
    candidates=search(x[:8],y[:8])
    step=time.process_time()-start
    new=[m for m in candidates if np.array_equal(forecast(m,np.array(x[8:])),y[8:])]
    ans=truth_after_export(seed,k)
    check(all(Program.load(encode(m)).run(list(range(N)))==predict(m,np.arange(N)).tolist() for m in new[:2]))
    return len(candidates),len(new),sum(predict(m,np.arange(N)).tolist()==ans for m in new),step
