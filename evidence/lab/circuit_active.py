"""Partial assignments maintained modulo symmetries. The final question is
reserved for an observed disagreement between complete executable graphs.
"""
from collections import Counter
from .circuit_induce import binary,shapes,normed,complete,value,Program,check
import numpy as np

def signature(t,known):
    leaves=iter(range(len(known)+100))
    def key(q):
        if q is None:return known.get(next(leaves),-1)
        return (q[0],tuple(sorted((key(r) for r in q[1]),key=repr)))
    return key(t)

def options(d):
    return [q for op in range(2) for q in shapes(d,op)]

def update(pool,forms,table,col,z,tol,meter):
    seen=set()
    keep=[]
    for i,known in pool:
        for j,v in enumerate(table[i]):
            meter['tested']+=1
            if abs(z-v)>tol or j in known:continue
            new={**known,j:col}
            key=i,signature(forms[i],new)
            if key in seen:
                meter['symmetric']+=1
                continue
            seen.add(key)
            keep.append((i,new))
    return keep

def initial_pool(trees):
    return [(i,{}) for i in range(len(trees))]

def singles(x):
    return {int(v.argmax()):int(i) for i,v in enumerate(x) if sum(v==4)==1}

def inverse(lib,trees,table,forms,X,ids,y):
    """Independent of the acquisition state. Reconstruct in order of
    restrictiveness. Keep all training rows for verification."""
    pool=initial_pool(trees)
    w=Counter()
    tol=2.2e-6/abs(y[1]-y[0])
    z=normed(y)
    at=singles(X[ids])
    hits=[]
    for col,j in at.items():
        hits.append((int(np.sum(abs(table-z[j])<=tol)),col,z[j]))
        w['screen']+=table.size
    for _,col,a in sorted(hits):
        pool=update(pool,forms,table,col,a,tol,w)
    return complete(lib,trees,X.shape[1],pool,X[ids],y,w),w

def cause(lib,trees,table,forms,X,ids,y,buy,disable=False):
    work=Counter()
    pool=initial_pool(trees)
    scale=y[1]-y[0]
    tol=2.2e-6/abs(scale)
    offered=singles(X)
    def hear(col):
        nonlocal pool
        idx=offered[col]
        if idx not in ids:
            legal=sorted({round(float(y[0]+scale*z),10) for i,p in pool for j,z in enumerate(table[i]) if j not in p})
            a=buy(idx,dict(test='single',size=len(pool),forecasts=len(legal),low=min(legal),high=max(legal)))
            ids.append(idx)
            y.append(a)
        pool=update(pool,forms,table,col,(y[ids.index(idx)]-y[0])/scale,tol,work)
    for col in sorted(offered):
        if offered[col] in ids:hear(col)
    for col in sorted(offered):
        if len(ids)>=15:break
        if offered[col] not in ids:hear(col)
    hypotheses=complete(lib,trees,X.shape[1],pool,X[ids],np.asarray(y),work)
    check(len(ids)==15)
    remaining=np.setdiff1d(np.arange(len(X)),ids)
    if not hypotheses:
        return [],work
    forecasts=np.stack([value(lib,t,X) for t in hypotheses])
    work['forecasts']+=len(X)*len(hypotheses)
    pred=y[0]+scale*(forecasts-forecasts[:,0:1])/(forecasts[:,[-1]]-forecasts[:,0:1])
    gaps=np.ptp(pred,axis=0)
    choice=int(remaining[np.argmax(gaps[remaining])])
    if disable or gaps[choice]<2.2e-6:
        choice=next((v for v in offered.values() if v not in ids),int(remaining[0]))
    q=pred[:,choice]
    observed=buy(choice,dict(test='separate',size=len(q),low=float(q.min()),high=float(q.max())))
    ids.append(choice)
    y.append(observed)
    return [t for t,z in zip(hypotheses,q) if abs(z-observed)<=2.2e-6],work

def compile_vm(lib,t,d,cut=False):
    """Each gather is a local map from child codes to a real value index.
    Remove the larger subtree input to the last operation by clamping it
    to code zero, keeping every other instruction and table unchanged."""
    nodes=[['input'],['constant',0]]
    def add(*n):
        nodes.append(list(n))
        return len(nodes)-1
    def make(q,root=False):
        if isinstance(q,int):
            return add('gather',0,[(i>>(d-1-q))&1 for i in range(2**d)]),[1.,4.]
        (a,A),(b,B)=make(q[1]),make(q[2])
        if root and cut:
            if len(A)>=len(B):a=1
            else:b=1
        addr=add('combine',add('affine',a,len(B),0),b)
        from .circuit_induce import run
        vals=[run(lib[q[0]],u,v) for u in A for v in B]
        if root:return add('gather',addr,[int(round(x*1e7)) for x in vals]),None
        lut={v:i for i,v in enumerate(dict.fromkeys(vals))}
        return add('gather',addr,[lut[v] for v in vals]),list(lut)
    out,_=make(t,True)
    return Program(dict(initial=[],nodes=nodes,out=out)).dump()
