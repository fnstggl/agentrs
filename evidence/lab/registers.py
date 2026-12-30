"""Induce sparse recurrent state from command/outcome streams.
A register transition is a unary Boolean function per symbol (0 hold, 1 set,
2 reset, 3 toggle). Grow a product state and fit a separate label per address.
No finite library of allowed devices. No generator imports.
"""
from collections import Counter
from random import Random
import numpy as np
from .graph import Program
from .relay import signature

A=16
LIMIT=4
BEAM=12
BASE=(tuple(1 if x&1 else 2 for x in range(A)),)
OPS=[[0,1],[1,1],[0,0],[1,0]]


def states(graph,word):
    s=0
    for a in word:
        s=sum(OPS[g[a]][(s>>j)&1]<<j for j,g in enumerate(graph))
        yield s


def refit(graph,data):
    cnt=[[0]*4 for _ in range(1<<len(graph))]
    for w,y in data:
        for s,z in zip(states(graph,w),y,strict=True):
            cnt[s][z]+=1
    return [r.index(max(r)) for r in cnt]


def export(graph,labels):
    nodes=[]
    def op(*args):
        nodes.append(list(args))
        return len(nodes)-1
    x=op('input')
    address=op('constant',0)
    for j,m in enumerate(graph):
        # Interpret each new binding as a truth table addressed by state and input.
        table=[OPS[a][s] for s in (0,1) for a in m]
        t=op('combine',op('affine',op('read',j),A,0),x)
        bit=op('gather',t,table)
        op('write',j,bit)
        address=op('combine',address,op('affine',bit,1<<j,0))
    return Program(dict(initial=[0]*len(graph),nodes=nodes,out=op('gather',address,labels))).dump()


def canonical(g):
    return tuple(sorted(set(m for m in g if max(m)>0 and (1 in m or 3 in m))))


def edit(graph,rng):
    # One insertion, rebinding or deletion. Parents with no useful switch
    # can grow a pair with opposing effects immediately.
    g=list(graph)
    if not g or (rng.random()<.19 and len(g)<LIMIT):
        a,b=rng.sample(range(A),2)
        g.append(tuple(1 if j==a else 2 if j==b else 0 for j in range(A)))
    else:
        i=rng.randrange(len(g))
        if rng.random()<.06:
            g.pop(i)
        else:
            h=list(g[i])
            for j in rng.sample(range(A),1+int(rng.random()<.22)):
                h[j]=rng.choice([0,0,0,1,2,3])
            g[i]=tuple(h)
    return canonical(g)


def predictors(candidates,words):
    g=np.zeros((len(candidates),LIMIT,A),np.uint8)
    for i,h in enumerate(candidates):
        if h:
            g[i,:len(h)]=h
    pow2=np.array([1,2,4,8],np.uint8)
    sets=((g==1).transpose(0,2,1).astype(np.uint8)@pow2)
    toggles=((g==3).transpose(0,2,1).astype(np.uint8)@pow2)
    keep=(((g==0)|(g==3)).transpose(0,2,1).astype(np.uint8)@pow2)
    s=np.zeros((len(g),len(words)),np.uint8)
    x=[]
    for a in np.array(words).T:
        s=((s & keep[:,a])^toggles[:,a])|sets[:,a]
        x.append(s)
    return np.stack(x,-1)


def rank(candidates,blocks,bill):
    n=len(candidates)
    hist=np.zeros(n*64,dtype=np.int64)
    for group in blocks:
        X,Y=zip(*group)
        arr=predictors(candidates,X)
        ix=64*np.arange(n)[:,None,None]+4*arr+np.asarray(Y)
        hist+=np.bincount(ix.ravel(),minlength=n*64)
        bill['transitions']+=arr.size*LIMIT
    h=hist.reshape(n,16,4)
    err=h.sum((1,2))-h.max(2).sum(1)
    occupied=(h.sum(2)>0).sum(1)
    # Sparse description prior, no state labels survive deployment.
    size=np.array([sum(x!=0 for m in g for x in m) for g in candidates])
    score=err+.22*size+.32*occupied
    bill['evaluations']+=n
    return np.argsort(score,kind='stable'),score,h.argmax(2)


def search(pool,blocks,key,rounds,bill,one=False):
    rng=Random(key)
    for _ in range(rounds):
        new=list(pool)
        for j in range(384):
            g=edit(pool[rng.randrange(len(pool))],rng)
            if not one or len(g)<=1:
                new.append(g)
        options=list(dict.fromkeys(new))
        # Charge duplicate/rejected slots too at a fixed per-round work cap.
        bill['proposals']+=384
        bill['rejected']+=384+len(pool)-len(options)
        batch=options+[()]*(384+BEAM-len(options))
        order,s,l=rank(batch,blocks,bill)
        ids=[j for j in order if j<len(options)][:BEAM]
        pool=[options[j] for j in ids]
    return pool,l[ids],s[ids]


def purchase(pool,labels,score,options,bill):
    p=predictors(pool,options)
    bill['forecast_steps']+=p.size*LIMIT
    answers=labels[np.arange(len(pool))[:,None,None],p]
    w=np.exp(-(score-score.min())*.5)
    w/=w.sum()
    prob=np.stack([(w[:,None,None]*(answers==v)).sum(0) for v in range(4)])
    worth=(1-(prob**2).sum(0)).mean(axis=1)
    j=int(np.argmax(worth))
    return (j if worth[j]>.001 else None),dict(j=j,worth=float(worth[j]),
            forecast=answers[:,j].tolist(),digest=signature([options,answers.tolist(),w.tolist()]))


def acquire(initial,ask,key):
    pool=[BASE,()]
    bill=Counter()
    paid=[]
    data=[]
    groups=[initial]
    for k in range(4):
        pool,labels,s=search(pool,groups,f'{key}/{k}',5,bill)
        batch=[]
        for j in range(2):
            rng=Random(f'{key}/offer/{k}/{j}')
            W=[[rng.randrange(A) for _ in range(10)] for _ in range(48)]
            index,receipt=purchase(pool,labels,s,W,bill)
            if index is None:
                return pool,paid,data,dict(bill)
            w=W[index]
            paid.append(receipt)
            batch.append([w,ask(w)])
            data.append(batch[-1])
        groups.append(batch)
    return pool,paid,data,dict(bill)
