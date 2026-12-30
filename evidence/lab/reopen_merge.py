"""Post-hoc diagnostic of missing support. Reopen earlier equivalence classes
on a contradiction using measurements only. Keep all source grammar costs
and give this same construction to a cold solver.
"""
import numpy as np
from collections import Counter,defaultdict
from itertools import combinations,combinations_with_replacement,product
from functools import lru_cache
from .merge_writer import canonical,inputs,predict,size,fit
from .alias_graph import nodes

@lru_cache(None)
def trees(S):
    if len(S)==1:return (S[0],)
    out=[]
    for n in range(len(S)-1):
        for prefix in combinations(S[1:],n):
            l=(S[0],)+prefix
            r=tuple(i for i in S if i not in l)
            for a,b,k in product(trees(l),trees(r),range(4)):
                out.append(canonical(k,a,b))
    return tuple(out)

@lru_cache(None)
def originals():
    terms=tuple(t for n in range(1,5) for S in combinations(range(6),n) for t in trees(S))
    assert len(terms)==15426
    return terms

def apply4(a,b):
    return (a+b,np.maximum(a,b),np.minimum(a,b),abs(a-b))

def cost(t):return size(t),str(t)

def dedup(terms,X,w):
    # Equal on all paid labels is insufficient. Retain distinctions that
    # could affect deployment by checking a common unlabeled fingerprint.
    terms=sorted(set(terms),key=cost)
    w['before']+=len(terms)
    if not terms:return [],np.empty((0,len(X)),int)
    tab=predict(terms,np.vstack((X,inputs(np.random.default_rng(107).choice(4096,64,replace=False)))))
    _,ids=np.unique(tab.astype(np.int16),axis=0,return_index=True)
    w['fingerprint_merges']+=len(terms)-len(ids)
    ids=sorted(ids)
    return [terms[i] for i in ids],tab[ids,:len(X)]

def atoms(X,w):
    # Detect differences in the outputs of programs that were previously
    # equivalent, including *hidden* nodes for which there was no feedback.
    T=originals()[:66]
    values=predict(T,X)
    groups=defaultdict(list)
    for p,v in zip(T,values):groups[tuple(v[:8])].append((p,v))
    candidates=[]
    for g in groups.values():
        for (l,u),(r,v) in combinations(g,2):
            for k,z in enumerate(apply4(u,v)):
                w['latent']+=1
                if not z[:8].any() and z[8:].any():candidates.append(canonical(k,l,r))
    return dedup(candidates,X,w)

def solve(seen):
    ids,y=np.asarray(seen).T
    X=inputs(ids)
    w=Counter()
    T=originals()
    P=predict(T,X)
    w['library']=len(P)
    err=fit(P,y)[2]
    match=np.where(err==0)[0]
    top=int(err.argmin())
    # Do not abandon smaller complete explanations without a contradiction.
    if len(match):return T[top],w,'old'
    initial=fit(P[:,:8],y[:8])[2]
    base,A=dedup([T[i] for i in np.where(initial==0)[0]],X,w)
    w['eligible']=len(base)
    if not base:return T[top],w,'none'
    single,M=atoms(X,w)
    pool=list(single)
    for l,r in combinations(single,2):
        pool.extend(canonical(k,l,r) for k in range(4))
    silent,H=dedup(pool,X,w)
    # Join any two compatible old outputs, or repair one with a latent
    # residual. A candidate must fit every purchased row before deployment.
    allterms=base+silent
    B=np.vstack([A,H])
    feasible={}
    def valid(t):
        if isinstance(t,int):return 3
        a,b=valid(t[1]),valid(t[2])
        return a+b if t[0]==0 else max(a,b)
    for i,(p,v) in enumerate(zip(base,A)):
        for k,F in enumerate(apply4(v,B[i+1:])):
            w['paired']+=len(F)
            d=F-F[:,:1]
            good=np.where(((d==y-y[0]).all(1))|((d==y[0]-y).all(1)))[0]
            for j in good:
                q=canonical(k,p,allterms[i+1+j])
                if valid(q)<=18 and size(q)<=11:feasible[q]='join' if i+1+j<len(base) else 'residual'
    w['feasible']=len(feasible)
    if not feasible:return T[top],w,'none'
    t=min(feasible,key=cost)
    return t,w,feasible[t]
