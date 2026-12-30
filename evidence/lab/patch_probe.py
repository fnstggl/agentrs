"""Experiment design on the current proposals only. No host or teacher."""
from collections import Counter
from functools import lru_cache
from itertools import product
from random import Random
import numpy as np
from .graph import check
from .patch_editor import Programs,walk
from .patch_complete import public_queries
from .patch_search import signature


def behavior(g,lights,fitted,work):
    # Moore machine with a pair of outputs per state. Remove unreachable
    # states and assign class numbers by BFS from reset, not by state ID.
    outputs=list(zip(lights,fitted))
    colors=outputs
    while True:
        work['refine']+=4*len(g)
        ids={}
        nxt=[]
        for c,row in zip(colors,g):
            code=c,tuple(colors[v] for v in row)
            nxt.append(ids.setdefault(code,len(ids)))
        if len(ids)==len(set(colors)):
            break
        colors=nxt
    order=[0]
    found={nxt[0]:0}
    result=[]
    for i in order:
        work['traverse']+=4
        row=[]
        for j in g[i]:
            if nxt[j] not in found:
                found[nxt[j]]=len(order)
                order.append(j)
            row.append(found[nxt[j]])
        result.append((*outputs[i],*row))
    return tuple(result)


def classes(bank,head,work,relabel=False):
    keys={}
    for i,n in enumerate(bank.count):
        lights=(head if relabel else bank.lamp)[i,:n].tolist()
        k=behavior(bank.graph(i),lights,head[i,:n].tolist(),work)
        keys.setdefault(k,i)
    return np.array(list(keys.values()),int)


def outcomes(bank,head,ix,work):
    q=public_queries()
    work['future']+=len(ix)*q.size
    last=walk(bank.take(ix),q)[:,:,-1]
    return head[ix[:,None],last]


def terminal(bank,head,relabel=False):
    work=Counter()
    reps=classes(bank,head,work,relabel)
    y=outcomes(bank,head,reps,work)
    total=np.stack([(y==i).sum(0) for i in range(4)])
    utility=total[y,np.arange(y.shape[1])].sum(1)
    ix=int(reps[utility.argmax()])
    return ix,dict(cost=dict(work),unique=len(reps),support=signature(reps.tolist()),
                   best=int(utility.max()),index=ix)


@lru_cache(None)
def pool():
    return tuple(product(range(4),repeat=6))


def replies(bank,lamps,work):
    n=len(bank.count)
    ix=np.arange(n)
    s=np.zeros((n,1),np.int16)
    codes=lamps[:,0,None].copy()
    for _ in range(6):
        s=bank.table[ix[:,None,None],s[:,:,None],np.arange(4)].reshape(n,-1)
        work['advance']+=s.size
        codes=(4*np.repeat(codes,4,axis=1)+lamps[ix[:,None],s])
    return codes.T


def gains(codes):
    # Count unequal ordered pairs exactly. Summing squared run lengths
    # avoids allocating a (4096,128,128) equality tensor.
    ordered=np.sort(codes,axis=1)
    w,n=codes.shape
    row,first=np.nonzero(np.column_stack((np.ones(w,bool),np.diff(ordered,axis=1)!=0)))
    lengths=np.diff(np.r_[row*n+first,w*n])
    return n*n-np.bincount(row,weights=lengths**2,minlength=w).astype(np.int64)


def design(codes,y,blocked,tape):
    ok=np.array([w not in blocked for w in pool()])
    gain=gains(codes)
    order=np.argsort(-gain,kind='stable')
    short=order[ok[order]&(gain[order]>0)][:64]
    if not len(short):
        i=int(Random(tape).choice(np.flatnonzero(ok).tolist()))
        return i,dict(gini=0,short=0,minimum=None)
    # Expected within-answer terminal mismatch under a uniform measure
    # on response functions. Divide by answer count once for conditioning
    # and once by total count to average over answers.
    dist=(y[:,None,:]!=y[None,:,:]).sum(2)
    same=codes[short,:,None]==codes[short,None,:]
    cost=((same*dist).sum(2)/same.sum(2)).sum(1)/(len(y)*y.shape[1])
    i=int(short[cost.argmin()])
    return i,dict(gini=int(gain[i]),short=len(short),minimum=float(cost.min()))


def ask_next(bank,head,paid,tape,relabel=False):
    work=Counter()
    reps=classes(bank,head,work,relabel)
    ix=reps if len(reps)<=128 else reps[np.linspace(0,len(reps)-1,128,dtype=int)]
    y=outcomes(bank,head,ix,work)
    lamps=head if relabel else bank.lamp
    codes=replies(bank.take(ix),lamps[ix],work)
    check(len(ix)>0 and codes.min()>=0 and codes.max()<4**7)
    blocked={tuple(w) for w,v in paid if len(w)==6}
    i,info=design(codes,y,blocked,tape)
    return dict(word=list(pool()[i]),cost=dict(work),unique=len(reps),
                retained=len(ix),slate=signature(ix.tolist()),reply=codes[i].tolist(),
                goals=signature(y.tolist()),**info)


def encode(ys):
    z=0
    for v in ys:
        z=4*z+v
    return z
