"""Conventional sparse reconstruction from paid count readings only."""
from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement,permutations
import ctypes as ct
import os
import numpy as np
from lab.graph import check

TRIPLES=tuple(permutations(range(12),3))
A,B,C=np.array(TRIPLES,np.int32).T
KINDS=("plain","select","store")


@lru_cache(1)
def native():
    f=ct.CDLL(os.environ["AGGREGATE_SPARSE_LIB"]).sparse_search
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*7
    f.restype=ct.c_int
    return f


def data(rows):
    check(2<=len(rows)<=32)
    for w,v in rows:
        check(len(w)==4 and all(type(u) is int and 0<=u<4096 for u in w))
        check(type(v) is int and 0<=v<=8)
    check(tuple(rows[0][0])==(0,)*4 and tuple(rows[1][0])==(4095,)*4)
    check(rows[0][1] in (0,8) and rows[1][1]==8-rows[0][1])
    flip=rows[0][1]//8
    w,y=zip(*rows)
    z=np.asarray(y,np.int32)
    return np.array(w[2:],np.uint16).reshape(-1,4),np.ascontiguousarray((8-z if flip else z)[2:]),flip


def dictionary(kind,words):
    n=len(words)
    def flags(x):
        return (x[:,None]>>np.arange(12))&1
    fb=flags(words[:,-1])
    if kind=="plain":
        return fb.T.astype(np.int16)
    if kind=="select":
        return np.where(fb[:,B],fb[:,A],fb[:,C]).T.astype(np.int16)
    state=np.zeros((n,len(TRIPLES)),np.int16)
    for x in words.T:
        lit=flags(x)
        state=np.where(lit[:,B],lit[:,A],state)
    return (state&fb[:,C]).T.astype(np.int16)


@lru_cache(1)
def plain_bank():
    ids=np.asarray(list(combinations_with_replacement(range(12),8)),np.int16)
    hist=np.zeros((len(ids),12),np.int16)
    for v in ids.T:
        hist[np.arange(len(v)),v]+=1
    return ids,hist


def plain(x,y):
    ids,hist=plain_bank()
    keep=np.arange(len(ids))
    cost=0
    for q,v in zip(x.T,y):
        cost+=len(keep)
        keep=keep[(hist[keep]@q)==v]
        if not len(keep):break
    programs=[]
    if len(keep):
        # Hypergeometric weights: 110 different unused choices per first channel.
        from math import comb
        order=sorted(keep.tolist(),key=lambda i:-prod_weight(hist[i],comb))
        for i in order[:24]:
            counts=Counter()
            v=[]
            for k in ids[i]:
                v.append(110*int(k)+counts[k])
                counts[k]+=1
            programs.append(v)
    return programs,dict(profiles=len(ids),tested=cost,feasible=len(keep),complete=True)


def prod_weight(v,comb):
    p=1
    for n in v:p*=comb(110,int(n))
    return p


def evidence(x,y):
    # Approximate correlated Gaussian likelihood and a regularized
    # distance for ranking partial supports, not a feasibility test.
    mu=x.mean(0)
    delta=x-mu
    cov=delta.T@delta/len(x)
    cov.flat[::len(y)+1]+=.025
    inv=np.linalg.inv(cov)
    r=y-8*mu
    likelihood=float(r@inv@r/8+np.linalg.slogdet(cov)[1])
    return likelihood,inv,mu


def sparse(x,y,scale,inv,mu):
    mask=x@(1<<np.arange(len(y),dtype=np.int64))
    no=int(sum(1<<j for j,w in enumerate(y) if not w))
    yes=int(sum(1<<j for j,w in enumerate(y) if w==8))
    allowed=np.flatnonzero(((mask&no)==0)&((mask&yes)==yes))
    stats=dict(eligible=len(allowed),complete=False,stop="insufficient_atoms")
    if len(allowed)<8:return [],stats
    by={}
    for j in allowed:by.setdefault(int(mask[j]),[]).append(int(j))
    slots=list(by.values())
    d=x[[v[0] for v in slots]]-mu
    line=d@inv
    benefit=(line@(y-8*mu))-.5*(line*d).sum(1)
    ids=np.argsort(-benefit,kind="stable")
    groups=[slots[i] for i in ids]
    a=np.array([mask[v[0]] for v in groups],np.uint32)
    size=np.array(list(map(len,groups)),np.int32)
    linear=np.rint(benefit[ids]*1024).astype(np.int32)
    gram=np.ascontiguousarray(np.rint(1024*(line[ids]@d[ids].T)),np.int32)
    out=np.empty((24,8),np.int32)
    counts=np.zeros(11,np.int64)
    n=native()(len(groups),len(y),scale,*(q.ctypes.data for q in (a,size,linear,gram,y,counts,out)))
    check(0<=n<=24)
    keys="expansions pairs prefixes atom_scans lookups links replacements evaluated frontier pair_trials best_loss".split()
    stats.update(zip(keys,counts.tolist(),strict=True))
    stop=("no_prefix" if not stats["frontier"] else
          "pair_limit" if stats["pair_trials"]>2500000*scale else
          "candidate_limit" if n==24 else "bounded")
    stats.update(signatures=len(groups),returned=n,stop=stop)
    if not n:stats["best_loss"]=None
    programs=[]
    for record in out[:n]:
        use=Counter()
        picks=[]
        for j in record:
            picks.append(groups[j][use[j]])
            use[j]+=1
        check(len(set(picks))==8)
        check(int(((x[picks].sum(0)-y)**2).sum())==stats["best_loss"])
        programs.append(picks)
    return programs,stats


# Exact cross moments of two component outputs on uniform independent switches.
# Entries index the event that every flag in a given mask is one.
_MASS=np.asarray([2.0**(-u.bit_count()) for u in range(4096)])


def moments(kind,ids):
    def prob(yes,no=0):
        return np.where((yes&no)==0,_MASS[yes|no],0.)
    a,b,c=1<<A,1<<B,1<<C
    if kind=="plain":
        return prob(a[ids,None]|a)
    u=a|b
    p,q,r=u[ids,None],b[ids,None],c[ids,None]
    if kind=="select":
        return prob(p|u)+prob(p|c,b)+prob(r|u,q)+prob(r|c,q|b)
    check(kind=="store")
    def terms(base):
        return prob(p|u|base),prob(p|base,b)+prob(u|base,q),prob(base,q|b)
    joint,mean=0.,0.
    always,one,neither=terms(0)
    for _ in range(7):
        joint=always+one*mean+neither*joint
        mean=.25+.5*mean
    always,one,neither=terms(r|c)
    return always+one*mean+neither*joint


def fitted_mean(x,y,stats):
    # Soft maximum-entropy match to the observed fraction of positive units.
    active=((x[:,y==0].sum(1)==0)&(x[:,y==8].sum(1)==(y==8).sum()))
    z=x[active]-y/8.
    coeff=np.zeros(len(y))
    rate=1/512
    def objective(v):
        stats["objective_calls"]=stats.get("objective_calls",0)+1
        arg=z@v
        mass=np.exp(arg-arg.max())
        return arg.max()+np.log(mass.sum())+.5*rate*(v@v),mass/mass.sum()
    loss,m=objective(coeff)
    for _ in range(16):
        gradient=m@z
        hess=(z.T*m)@z-np.outer(gradient,gradient)+rate*np.eye(len(y))
        direction=np.linalg.solve(hess,gradient+rate*coeff)
        if abs(direction).max()<1e-8:
            break
        for b in range(10):
            t=coeff-direction*2.**(-b)
            new,w=objective(t)
            if new<loss:
                coeff,m,loss=t,w,new
                break
        else:break
    out=np.zeros(len(x))
    out[active]=m*8
    return out


def rank(kind,x,y,picks,stats):
    if len(picks)==1 or kind=="plain":
        stats["chosen"]=0
        return picks[0]
    weights=fitted_mean(x,y,stats)
    ids=np.unique(np.array(picks))
    gram=moments(kind,ids)
    val=gram@weights
    stats["cross_moments"]=int(gram.size)
    def cost(key):
        v=picks[key]
        i=np.searchsorted(ids,v)
        return round(float(gram[i][:,v].sum()-2*val[i].sum()),10)
    ix=min(range(len(picks)),key=cost)
    stats["chosen"]=ix
    return picks[ix]


def model(kind,picks,flip):
    return (kind,tuple(sorted(TRIPLES[j] for j in picks)),flip)


def solve(rows,budget=1):
    check(type(budget) is int and 1<=budget<=10)
    words,y,flip=data(rows)
    n=len(y)
    candidates=[]
    bill={}
    sim=steps=0
    for kind in KINDS:
        if kind!="store":
            seen={}
            if any(seen.setdefault(int(w[-1]),int(v))!=v for w,v in zip(words,y,strict=True)):
                bill[kind]=dict(inconsistent_final_mask=True)
                continue
        x=dictionary(kind,words)
        sim+=n*len(x)
        steps+=n*len(x)*(4 if kind=="store" else 1)
        if kind=="plain":
            picks,stats=plain(x,y)
        else:
            loss,inv,mu=evidence(x,y)
            picks,stats=sparse(x,y,budget,inv,mu)
            stats["gaussian"]=round(loss,8)
        bill[kind]=stats
        if picks:
            candidates.append((stats.get("best_loss",0),stats.get("gaussian",-1e6),kind,picks,x))
        if kind=="plain" and picks:break
    if not candidates:
        first=[110*i for i in range(8)]
        selected=model("plain",first,flip)
        val=dictionary("plain",words)[:8].sum(0)
        sim+=n*12
        steps+=n*12
        loss=int(((val-y)**2).sum())
    else:
        loss,_,kind,picks,x=min(candidates,key=lambda z:z[:3])
        best=rank(kind,x,y,picks,bill[kind])
        selected=model(kind,best,flip)
    operations="tested expansions pairs atom_scans pair_trials links replacements".split()
    work=sum(d.get(k,0) for d in bill.values() for k in operations)
    return selected,dict(rows=len(rows),probes=len(rows),budget=budget,fit=loss==0,loss=loss,work=work,
                         complete=False,methods=bill,simulations=sim,steps=steps,
                         fallback=not candidates)
