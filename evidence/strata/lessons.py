"""Conditional practice copies on single bands. Only paid scalar replies reach the loss."""
import numpy as np
from lab.graph import check
from work.route import digest
from . import buyer,practice,utility,model
from .utility import answer

CLONES=128
OFFERS=48
GOALS=16


def prefix(rng):
    # A fresh hidden walk and independent sensor supply only count replies.
    count=int(rng.choice([1,2,2,3,3,4,5]))
    w=rng.integers(192,size=(count,32))
    w[:rng.integers(count+1),1::2]=192
    a=int(rng.integers(12))
    c=[a]
    for step in rng.integers(-1,2,size=7):
        c.append(int(np.clip(c[-1]+step,0,11)))
    hit=np.pad(practice.occupied(np.array([c])),((0,0),(0,1)))
    mode=rng.integers(2,size=1)
    measured=answer(hit,mode,practice.aliases(w))[0]
    return w,measured


def posterior(w,y):
    bank=practice.practice_prior()
    d,r=model.counts(bank,practice.aliases(w))
    rows=np.stack([(v==y).all(1) for v in (d,r)])
    mode,indices=np.nonzero(rows)
    check(len(indices)>0)
    return indices,mode


def compatible(indices,mode,rng,n):
    # Draw with replacement by proposal multiplicity. No labels are
    # returned by the copier to the policy. These are independent
    # materials conditioned on one opening, not extra independent groups.
    j=rng.integers(len(indices),size=n)
    return practice.practice_prior()[indices[j]],mode[j]


def expand(field):
    return np.pad(np.repeat(field[:,:96].reshape(-1,8,12),2,1).reshape(-1,192),((0,0),(0,1)))


def alternatives(rng,field,mode,p):
    anchor=buyer.code(rng.integers(192,size=4).tolist())
    words=rng.integers(192,size=(8,32)).tolist()
    words+=[buyer.code(q) for q in rng.integers(192,size=(8,4)).tolist()]
    words+=[buyer.encode(q,rng.permutation([1,2,4,8,16]).tolist(),False)
            for q in rng.integers(192,size=(8,5)).tolist()]
    words+=[buyer.encode(q,[1,1,2,2,4,4,8,10],False) for q in rng.integers(192,size=(8,8)).tolist()]
    reference=rng.integers(192,size=(utility.REFERENCE,48))
    _,gains,entropy,_=utility.describe(words,anchor,field,mode,p,reference)
    elite=np.column_stack([v.argsort(kind='stable')[-2:][::-1] for v in
                          [entropy,*gains.T]]).ravel().tolist()
    words+=utility.edits(words,elite,field,p,rng,16)
    check(len(words)==OFFERS)
    return words,anchor,reference


def measured(worlds,mode,words,anchor,goals):
    replies=answer(worlds,mode,practice.aliases(np.asarray([[192]*32,anchor,*words])))
    y=answer(worlds,mode,practice.aliases(goals))
    a,b=utility.outcomes(replies,y,np.ones(len(worlds)))
    return utility.gains(a,b),replies,y


def lesson(h,j):
    rng=np.random.default_rng([741183,h,j])
    w,y=prefix(rng)
    indices,modes=posterior(w,y)
    n=int(rng.choice([16,32,64,96]))
    field,mode=compatible(indices,modes,rng,n)
    field=expand(field)
    p=np.ones(n)/n
    words,anchor,ref=alternatives(rng,field,mode,p)
    x,raw,entropy,forecasts=utility.describe(words,anchor,field,mode,p,ref)
    # Generate targets only after computing every candidate input.
    worlds,hidden=compatible(indices,modes,rng,CLONES)
    goals=rng.integers(192,size=(GOALS,48))
    target,obs,future=measured(worlds,hidden,words,anchor,goals)
    check((answer(worlds,hidden,practice.aliases(w))==y).all())
    def seal(*arr):
        return digest(b''.join(np.ascontiguousarray(a).tobytes() for a in arr))
    info=dict(opening=seal(w,y),design=seal(words,anchor,ref,forecasts),feedback=seal(goals,obs,future),
           n=len(w),compatible=len(indices),bank=n,prior=2*len(practice.practice_prior())*len(w),
           predictions=n*(32+OFFERS+4+2*utility.REFERENCE),
           queries=len(w)+CLONES*(len(w)+OFFERS+2+GOALS),
           pulses=32*(len(w)+CLONES*(len(w)+OFFERS+2))+48*CLONES*GOALS)
    # Rotate by a random nonzero number of alternatives, separately
    # per episode, preserving the two future conditions as a pair.
    return x,target.astype('f'),np.roll(target,int(rng.integers(1,OFFERS)),axis=0).astype('f'),info
