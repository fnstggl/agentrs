"""Preserve competing *internal* computations, even when initial signals match."""
from itertools import combinations,product
from collections import defaultdict
from .merge_writer import *

def nodes(t):
    yield t
    if not isinstance(t,int):
        for child in t[1:]:yield from nodes(child)

def alias_space(trees,first,bill,cap=16):
    ids,y=np.asarray(first).T
    X=inputs(ids)
    # One identical input column may stand in for several roles. Reopen
    # all substitutions, never let one arbitrary training tie decide.
    peers={i:[j for j in range(6) if np.array_equal(X[:,i],X[:,j])] for i in range(6)}
    def rebind(t):
        if isinstance(t,int):return peers[t]
        return [canonical(t[0],a,b) for a,b in product(rebind(t[1]),rebind(t[2]))]
    bank={}
    for t in trees:
        for p in rebind(t):
            leaves=[u for u in nodes(p) if isinstance(u,int)]
            if len(set(leaves))==len(leaves):bank[p]=None
    graph,a,b,loss=select(list(bank),X,y,cap)
    base=[p for p,v in zip(graph,loss) if v==loss[0]]
    bits=list(dict.fromkeys(u for t in base for u in nodes(t)))
    bits+= [i for i in range(6) if i not in bits]
    by=defaultdict(list)
    for t,v in zip(bits,predict(bits,X)):by[tuple(v)].append(t)
    # Group by public execution, not symbolic equivalence. Allow joining
    # agreeing nodes and introducing detectors silent in old contexts.
    alternatives={}
    silent={}
    for group in by.values():
        for t in group:alternatives[t]=[t]
        for l,r in combinations(group[:12],2):
            for k in range(4):
                j=canonical(k,l,r)
                bill['candidate_nodes']+=1
                if size(j)>7:continue
                v=predict([l,j],X)
                if np.array_equal(v[0],v[1]):
                    alternatives[l].append(j)
                    alternatives[r].append(j)
                if not v[1].any():silent[j]=None
    def extend(t):
        opts=alternatives[t][:8]
        if not isinstance(t,int):
            for l,r in product(extend(t[1])[:10],extend(t[2])[:10]):
                if 1+size(l)+size(r)<=7:opts.append(canonical(t[0],l,r))
        return list(dict.fromkeys(opts))
    silent=sorted(silent,key=size)[:10]
    reserve=list(silent)
    for l,r in combinations(silent,2):
        reserve.extend(canonical(k,l,r) for k in range(4))
    out=dict.fromkeys(base)
    for g in base:
        out.update(dict.fromkeys(extend(g)))
        for j in reserve:
            if size(g)+size(j)+1<=11:
                for k in range(4):out[canonical(k,g,j)]=None
    # Detect overflow-prone designs, and require the original responses.
    # Bounds depend only on syntax and the public input range.
    def bound(t):
        if isinstance(t,int):return 3
        a,b=map(bound,t[1:])
        return a+b if t[0]==0 else max(a,b)
    valid=[t for t in out if bound(t)<=18 and size(t)<=11]
    errors=fit(predict(valid,X),y)[2]
    bill.update(dict(rebound=len(bank),bases=len(base),silent=len(silent),
                     tested=len(out),survive=int(sum(errors<=loss[0]))))
    return [p for p,w in zip(valid,errors) if w<=loss[0]]
