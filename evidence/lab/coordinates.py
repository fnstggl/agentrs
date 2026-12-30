"""Recover binary coordinates from disagreements between historical sensors.
Solver sees an executable source, practice responses and paid endpoint labels.
"""
from collections import deque
from itertools import combinations
from math import log2
import numpy as np
from .graph import Program,check


def topology(source,alphabet=4):
    p=Program.load(source)
    states=[p.initial]
    ids={p.initial:0}
    words=[()]
    transitions=[]
    for j,s in enumerate(states):
        row=[]
        for a in range(alphabet):
            t,_=p.step(s,a)
            if t not in ids:
                check(len(states)<128)
                ids[t]=len(states)
                states.append(t)
                words.append(words[j]+(a,))
            row.append(ids[t])
        transitions.append(row)
    return np.array(transitions),np.array(states),words


def canonical(parts):
    # Discard duplicates and arbitrary polarity, orient around reset.
    return np.unique(parts^parts[:1],axis=1)


def recover(Y):
    # Each column is one past task. Infer an undirected adjacency if
    # either state names the other as a nearest behavioral neighbor.
    n=len(Y)
    dist=(Y[:,None]!=Y[None]).sum(2)
    np.fill_diagonal(dist,Y.shape[1]+1)
    near=dist==dist.min(1)[:,None]
    near|=near.T.copy()
    geodesic=np.where(near,1,n+1)
    np.fill_diagonal(geodesic,0)
    for k in range(n):
        geodesic=np.minimum(geodesic,geodesic[:,k,None]+geodesic[None,k])
    i,j=np.where(np.triu(near,1))
    parts=canonical((geodesic[:,i]<geodesic[:,j]).astype(int))
    ok=(len(parts.T)<=10 and np.array_equal(geodesic,(parts[:,None]!=parts[None]).sum(2)))
    return parts if ok else None,dict(edges=len(i),width=len(parts.T),isometric=ok)


def unions(Y):
    # Independent strong alternative: most frequent balanced unions of
    # two nonoverlapping minority sets, no nearest neighbor information.
    Y=Y^(Y.mean(0)>.5).astype(int)
    i,j=np.triu_indices(Y.shape[1],1)
    m=Y[:,i]+Y[:,j]
    m=m[:,(m.max(0)==1)&(m.sum(0)*2==len(Y))]
    if m.shape[1]==0:
        return None
    parts,count=np.unique(m^m[:1],axis=1,return_counts=True)
    return parts[:,np.argsort(-count,kind='stable')[:int(log2(len(Y)))]]


def hypotheses(X):
    # No table of functions. Maintain only variable sets and observed votes.
    tests=[a for n in range(4) for a in combinations(range(X.shape[1]),n)]
    codes=np.stack([X[:,a]@(1<<np.arange(len(a))) for a in tests])
    return tests,codes


def evaluate(tests,codes,rows):
    # Marginalize independent equiprobable leaf labels. Inconsistent supports
    # have zero mass. Every test has the same prior probability.
    a,b=np.array(rows).T
    low=np.zeros((len(tests),8),int)
    high=np.zeros_like(low)
    for i,y in rows:
        buf=high if y else low
        buf[np.arange(len(buf)),codes[:,i]]+=1
    active=(low*high).sum(1)==0
    weight=active*2.**(-np.count_nonzero(low+high,axis=1).astype(float))
    labels=np.divide(high,low+high,out=np.full_like(low,.5,dtype=float),where=(low+high)>0)
    pred=labels[np.arange(len(tests))[:,None],codes]
    if not active.any():
        # Misspecified model. Fit the least conflicting partition using votes.
        miss=np.minimum(low,high).sum(1)
        weight=(miss==miss.min()).astype(float)
    weight/=weight.sum()
    rank=int(weight.argmax())
    disagreement=weight@(pred*pred)-(weight@pred)**2
    return rank,weight@pred,disagreement,int(active.sum())


def fit(X,use,rows):
    codes=X[:,use]@(1<<np.arange(len(use)))
    tally=[0]*(1<<len(use))
    for x,y in rows:
        tally[codes[x]]+=2*y-1
    return [int(v>0) for v in tally]


def synthesize(edges,X,use,head):
    # Conjugate the learned dynamics into the induced coordinates. No sensor
    # library or mapping from old states to new states at deployment.
    n,d=X.shape
    check(n==1<<d)
    packed=X@(1<<np.arange(d))
    check(len(set(packed))==n)
    table=packed[edges[np.argsort(packed)]].flatten().tolist()
    nodes=[]
    def add(*op):
        nodes.append(list(op))
        return len(nodes)-1
    symbol=add('input')
    bits=[add('read',i) for i in range(d)]
    def pack(indices):
        code=add('constant',0)
        for i in reversed(indices):
            code=add('combine',add('affine',code,2,0),bits[i])
        return code
    ix=add('combine',add('affine',pack(range(d)),edges.shape[1],0),symbol)
    dest=add('gather',ix,table)
    for j in range(d):
        add('write',j,add('gather',dest,[(k>>j)&1 for k in range(n)]))
    out=add('gather',pack(use),head)
    return Program(dict(initial=X[0].tolist(),nodes=nodes,out=out))


def acquire(X,opening,ask,selector=None):
    tests,codes=hypotheses(X)
    rows=list(opening)
    log=[]
    for j in range(8):
        lead,p,d,count=evaluate(tests,codes,rows)
        d[[i for i,y in rows]]=-1
        i=int(d.argmax()) if selector is None else int(selector[j])
        check(d[i]>=0)
        log.append(dict(size=count,lead=tests[lead],x=i,forecast=float(p[i]),variance=float(d[i])))
        rows.append((i,ask(i)))
    return rows,log,tests[evaluate(tests,codes,rows)[0]]


def batch(X,rows):
    # Separate implementation. Count occupied values via Python dictionaries.
    best=None
    for n in range(4):
        for use in combinations(range(X.shape[1]),n):
            groups={}
            for x,y in reversed(rows):
                groups.setdefault(tuple(X[x,list(use)]),[0,0])[y]+=1
            misses=sum(min(v) for v in groups.values())
            key=(misses,len(groups) if not misses else 0,n,use)
            if best is None or key<best:
                best=key
    return best[-1]


def script(X,opening):
    # Precommit a balanced design maximizing separation of yet-aliased
    # pairs of states in the induced coordinate projections.
    _,codes=hypotheses(X)
    chosen=[i for i,y in opening]
    for _ in range(8):
        gain=(codes[:,None,:]!=codes[:,chosen,None]).all(1).sum(0)
        gain[chosen]=-1
        chosen.append(int(gain.argmax()))
    return chosen[-8:]
