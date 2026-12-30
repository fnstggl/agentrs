"""Canonical role order and whole-orbit support selection under tied signatures.

An engineering repair for the permutation counterexample. No retraining or
revision of earlier results. The sparse route never exceeds six distinct pairs.
"""
from collections import defaultdict
from itertools import combinations
import numpy as np
from lab.graph import check
from . import features,structure,project
from .propose import forecast,old


def remap(rows,order):
    # order maps old slot to new slot.
    check(sorted(order)==list(range(8)))
    def send(plan):
        return [sum(((m>>i)&1)<<int(slot) for i,slot in enumerate(order)) for m in plan]
    return [[send(a),send(b),y] for a,b,y in rows]


def normalize(rows):
    masks=[t for a,b,_ in rows for t in a+b]
    bits=[tuple((v>>i)&1 for v in masks) for i in range(8)]
    perm=sorted(range(8),key=bits.__getitem__)
    unique=sorted(set(bits))
    cls=[unique.index(bits[k]) for k in perm]
    return remap(rows,[perm.index(i) for i in range(8)]),perm,cls


def orbits(cls):
    grouped=defaultdict(list)
    for k,(i,j,delay) in enumerate(features.LINKS):
        a,b=cls[i],cls[j]
        if not delay:
            a,b=min(a,b),max(a,b)
        grouped[a,b,delay].append(k)
    return list(grouped.values())


def unmap(w,perm):
    result=np.zeros_like(w)
    for v,(i,j,d) in zip(w,features.LINKS,strict=True):
        i,j=perm[i],perm[j]
        if not d and i>j:
            i,j=j,i
        result[features.INDEX[i,j,d]]=v
    return result


def tied(heads,blocks):
    # Columns are disjoint orbit indicators. Duplicate unordered pairs
    # (e.g. reciprocal delays within a class) cannot enter the sparse fit.
    basis=np.zeros((84,len(blocks)))
    for k,block in enumerate(blocks):
        basis[block,k]=1
    gram=structure.gram()
    jac=basis.T@gram
    cov=jac@basis
    chosen=[]
    history=[]
    for depth,w in enumerate(heads):
        cross=jac@w
        best=-np.inf
        win=[]
        for count in (0,1,2):
            for extra in combinations([u for u in range(len(blocks)) if u not in chosen],count):
                options=chosen+list(extra)
                terms=[k for t in options for k in blocks[t]]
                if len(terms)>2*(depth+1) or len(terms)!=len(set(features.GROUP[terms])):
                    continue
                weights=np.linalg.solve(cov[np.ix_(options,options)],cross[options])
                value=cross[options]@weights
                if value>best:
                    best=value
                    win=options
                    result=basis[:,options]@weights
        chosen=win
        history.append([blocks[j] for j in win])
    check(np.count_nonzero(result)<=6)
    return result,history


def emit(agent,rows):
    if old(rows)[1]:
        return [],[],[]
    canonical,perm,cls=normalize(rows)
    heads,_=forecast(agent,canonical)
    blocks=orbits(cls)
    dense=heads[-1].astype(float).copy()
    for b in blocks:
        dense[b]=dense[b].mean()
    if len(set(cls))==8:
        plan=structure.path(heads)
        w=structure.dense(plan[-1])
        history=[[[j] for j in s['terms']] for s in plan]
    else:
        w,history=tied(heads,blocks)
    # Quantize before leaving canonical order to fix the summation order.
    def export(x):
        spec=project.quantize(x)
        return dict(spec,edges=unmap(np.asarray(spec['edges']),perm).tolist())
    return export(w),export(dense),history
