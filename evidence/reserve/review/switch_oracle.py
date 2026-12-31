"""Enumerate simultaneous exchange steps independently on selected prefixes."""
from collections import Counter
from functools import lru_cache
import math

import numpy as np
from reserve.review import guided_bank as bank,bench_search as search

r,h,check=bank.r,bank.h,bank.check
SOURCE={'joint':'real','neutral':'real','ordinary':'flat','scramble':'scrambled'}
CASES=(('joint','rival',388700,'Reserve',16),('joint','mix',388700,'Reserve',16),
       ('joint','atlas',388700,'Reserve',16),('joint','distinct',388702,'Reserve',32),
       ('joint','atlas',388700,'Fill',32),('neutral','rival',388700,'Reserve',32),
       ('ordinary','mix',388700,'Fill',16),('scramble','distinct',388700,'Reserve',32))
EDGES=np.array([2**u+2**v for u,v in h.PAIRS],np.int32)
JOBS={int(v):j for j,v in enumerate(EDGES)}
LOWER=np.tril_indices(24,-1)


class Shuffle:
    def __init__(self,n):
        self.state=9394700011+n

    def next(self):
        z=self.state
        z^=(z<<13)%(2**64)
        z^=z>>7
        z^=(z<<17)%(2**64)
        self.state=z
        return z

    def cycle(self,x):
        for i in range(len(x)-1,0,-1):
            j=(self.next()*(i+1))>>64
            x[i],x[j]=x[j],x[i]


@lru_cache(None)
def endstate(n,blocks,blocked):
    # Each pass shuffles 45 locations and each nonempty block consumes one scalar.
    rng=Shuffle(n)
    for _ in range(44*(blocks//45)+blocks-blocked):
        rng.next()
    return rng.state


def orientations(jobs,ab):
    """Fix the least third endpoint, then flip all combinations of the rest."""
    direct=EDGES[ab]
    adjacent=(jobs & direct)!=0
    outside=np.where(adjacent,jobs & ~direct,0)
    roles=sorted(set(outside)-{0})[1:]
    if not roles:
        return None
    columns=np.zeros(24,np.uint16)
    for k,v in enumerate(roles):
        columns[outside==v]=1<<k
    ids=np.arange(1<<len(roles),dtype=np.uint16)
    ids[1:]=ids[:0:-1].copy()
    edit=(ids[:,None]&columns)!=0
    result=jobs ^ np.where(edit,direct,np.int32(0))
    return result,np.count_nonzero(edit,axis=1)


def paid(x,y,mode,points):
    # Use the independent direct augmenting-path and binary rank reader.
    n=len(points)
    data=np.zeros((n,26),np.int32)
    data[:,1:25]=points
    data[:,-1]=mode
    replies=np.zeros((n,x.size),np.uint8)
    prices=np.empty((n,2),np.int32)
    for offset in range(0,n,64):
        check(not bank.native().responses(min(n-offset,64),*x.shape,
                    data[offset:].ctypes.data,x.ctypes.data,y.ctypes.data,
                    replies[offset:].ctypes.data,prices[offset:].ctypes.data),'direct replay')
    return prices


def values(points,guide):
    i,j=LOWER
    contributions=np.where((points[:,i]&points[:,j])!=0,guide[LOWER],0.)
    return np.cumsum(contributions,axis=1)[:,-1]*2/24*24*.5


def draw(masses,u):
    cdf=np.cumsum(masses)
    picked=np.searchsorted(cdf,cdf[-1]*u,side='right')
    return int(picked) if picked<len(masses) else 0


def replay(x,y,parent,guide,tilt,w):
    models,prices=bank.programs(parent)
    terms=search.observations(x,y)
    rates={j:search.forms(terms,j+8)[0] for j in (1,2)}
    x=np.ascontiguousarray(x,np.int32)
    y=np.ascontiguousarray(y,np.int32)
    y=y^y[0,0]
    rng=Shuffle(len(x))
    totals=Counter(blocks=0,offers=0,accepted=0,blocked=0,multi=0,triple=0,more=0,changed=0,attempts=0)
    exams=Counter()
    pool=list(parent)
    seen={(m[0],bank.proxy.pool_key(m)) for m in models}
    optimum=parent[0][1]
    example=[0]*8
    for idx,m in enumerate(models[:6]):
        mode=bank.KINDS.index(m[0])
        exams[mode]+=1
        point=np.asarray(h.masks(m)[1:],np.int32)
        check(np.array_equal(paid(x,y,mode,[point])[0],prices[idx]),'parent price')
        order=list(range(45))
        for temp in [.65,.3,.09]:
            rng.cycle(order)
            for ab in order:
                totals['blocks']+=1
                items=orientations(point,ab)
                if items is None:
                    totals['blocked']+=1
                    continue
                choices,edits=items
                counts=paid(x,y,mode,choices)
                energy=counts[:,0]
                best=int(energy.argmin())
                masses=[math.exp(int(energy[best]-v)/temp) for v in energy]
                u=(rng.next()>>11)/2**53
                original=draw(masses,u)
                chosen=original
                if tilt:
                    merit=values(choices,guide)
                    chosen=draw([v*math.exp(tilt*float(q-merit[0])) for v,q in zip(masses,merit)],u)
                totals.update(offers=len(choices)-1,attempts=2,accepted=int(chosen>0),
                              more=int(edits[chosen]>1),multi=int((edits>1).sum()),
                              triple=int((edits>2).sum()),changed=int(original!=chosen))
                exams[mode]+=len(choices)-1
                if edits[best]>1 and int(energy[0]-energy[best])>example[4]-example[5]:
                    example=[totals['blocks'],*h.PAIRS[ab],int(edits[best]),int(energy[0]),
                             int(energy[best]),len(choices),int(edits[chosen])]
                for i in (best,chosen):
                    cost,miss=map(int,counts[i])
                    if cost>optimum+3:
                        continue
                    codes=[JOBS[int(v)] for v in choices[i]]
                    proposal=bank.KINDS[mode],tuple(h.PAIRS[j] for j in codes)
                    key=proposal[0],bank.proxy.pool_key(proposal)
                    if key in seen:
                        continue
                    seen.add(key)
                    optimum=min(optimum,cost)
                    pool.append([mode,cost,miss,''.join(bank.CODES[j] for j in codes)])
                point=choices[chosen]
            pool=sorted(pool,key=lambda z:(z[1],z[2]))[:72]
    terms_checked=sum(rates[j]*count for j,count in exams.items())
    r.same(totals,{k:w[k] for k in totals},'exchange counts')
    r.same([pool,optimum,len(seen),example,terms_checked,rng.state],
           [w['bank'],w['best'],w['fits'],w['example_switch'],w['search']['scored_ranks'],w['tape']],
           'complete step replay')
    return dict(blocks=totals,rates=rates,evaluations=exams,terms=terms_checked,pool=r.digest(pool))
