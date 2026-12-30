"""Factorized competing synthesis from the public two-response port only."""
from itertools import combinations
import numpy as np
from .graph import check

ALL=tuple(combinations(range(8),3))
MASK=np.array([sum(1<<j for j in t) for t in ALL])
FEED=np.array([1<<j for j in range(5)])
OK=((MASK[:,None] & np.arange(256))==MASK[:,None]).astype(float)
MEMBER=((MASK[None,:] >> np.arange(8)[:,None]) & 1).astype(bool)


def masks_to_graph(spec):
    return [[j for j in range(8) if (int(m)>>j)&1] for m in spec[:5]],bool(spec[5])


def condition(data,shared=True):
    flip=data[0][1][0]
    keep=True
    ok=np.ones((2,5,len(MASK)),bool)
    for (i,m,full),out in data:
        a,b=(x^flip for x in out)
        y=int(m&int(FEED[i])!=0)
        keep &= a==y and b==(1 if full else y)
        for spend in (0,1):
            second=1 if full else (0 if spend else a)
            ok[spend,i] &= (OK[:,m]==a) & (second==b)
    support=ok[:,None,:,:] & (MEMBER if shared else np.ones((1,len(MASK)),bool))[None,:,None,:]
    denom=21 if shared else 56
    num=support.sum(3)
    mass=(num/denom).prod(2)/(support.shape[1]*2)
    total=mass.sum()+int(keep)
    check(total>0)
    weight=mass/total
    local=support/np.maximum(num[:,:,:,None],1)
    return keep,weight,local,flip


def probabilities(state):
    keep,w,local,_=state
    by=np.einsum('mc,mcij->mij',w,local)
    # Success always gives two identical replies without depletion.
    p=by@OK
    if keep:
        p[0]+=(1-w.sum())*((FEED[:,None]&np.arange(256))!=0)
    return np.stack((1-p.sum(0),p[0],p[1]),axis=2).clip(0.,1.)


def query(state,step,policy):
    if policy=='blind':
        return [step%5,255^(1<<((step//5+step%5)%8)),0]
    p=probabilities(state)
    u=1-np.square(p).sum(2)
    # Deterministic rotation only among exact numerical ties.
    good=np.argwhere(u>=u.max()-1e-12)
    i,m=map(int,good[step%len(good)])
    return [i,m,0]


def proposals(state,seed=1942,count=128):
    keep,mass,p,_=state
    rng=np.random.default_rng(seed)
    w=np.r_[mass.ravel(),max(0.,1-mass.sum()) if keep else 0.]
    draw=rng.choice(len(w),size=count,p=w/w.sum())
    modes,shared=divmod(np.minimum(draw,mass.size-1),mass.shape[1])
    local=p[modes,shared]
    u=rng.random((count,5,1))
    ids=np.minimum((local.cumsum(2)<=u).sum(2),len(MASK)-1)
    programs=np.column_stack((MASK[ids],modes))
    programs[draw==mass.size]=[*FEED,0]
    return programs


def evaluate(plant,words):
    # Independent rapid simulation for planning on *unlabelled* public words.
    ws=np.array(words)
    stock=np.broadcast_to(ws[:,0],(len(plant),len(ws))).copy()
    for j in range(1,ws.shape[1],2):
        need=plant[:,ws[:,j]-256]
        possible=(stock&need)==need
        stock &= ~np.where(possible & (plant[:,5,None]>0),need,0)
        if j+1<ws.shape[1]:
            stock |= ws[:,j+1]-261
    return possible


def select(state,design,schedule=1942):
    options=proposals(state,schedule)
    pred=evaluate(options,design)
    loss=np.square(pred-pred.mean(0)).sum(1)
    ordered=np.argsort(loss,kind='stable')
    choice=options[ordered[0]]
    if state[0]:
        choice=np.r_[FEED,0]
    return choice.tolist(),options,loss
