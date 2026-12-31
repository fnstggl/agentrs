"""Capacity pruning and approximate reweighting across the exact local supports."""
import numpy as np
from .local import RULE
from .records import require

MASKS=np.arange(1,255)
CAPACITY=np.array([3*int(i).bit_count() for i in MASKS])
SHAPES=np.arange(8)


def filter_roles(sets):
    choices=sets.copy()
    count=0
    while True:
        count+=1
        changed=False
        for role in range(3):
            domains=np.array([np.bitwise_or.reduce(1<<RULE[q,role]) for q in choices])
            inside=(domains[:,None]|MASKS)==MASKS
            deficit=CAPACITY-inside.sum(0)
            if deficit.min()<0:
                return None,count
            equal=deficit==0
            if not equal.any():
                continue
            forbid=np.bitwise_or.reduce(np.where(inside[:,equal],0,MASKS[equal]),axis=1)
            for j in np.flatnonzero(domains&forbid):
                codes=choices[j]
                choices[j]=codes[(1<<RULE[codes,role])&forbid[j]==0]
                if not len(choices[j]):
                    return None,count
                changed=True
        if not changed:
            return choices,count


def entropy_fit(sets,steps=48):
    # Iteratively rescale columns of the 24 independent probability vectors.
    # This is an approximation. It need not give exact joint probabilities.
    lengths=list(map(len,sets))
    keys=np.repeat(np.arange(24),lengths)
    choices=RULE[np.concatenate(sets),:3]
    w=np.ones(len(keys))/np.repeat(lengths,lengths)
    for i in range(steps):
        role=choices[:,i%3]
        mass=np.bincount(role,w,minlength=8)
        require((mass>0).all(),'empty capacity')
        w*=3/mass[role]
        w/=np.bincount(keys,w)[keys]
    residual=max(float(np.max(abs(np.bincount(role,w,minlength=8)-3))) for role in choices.T)
    return np.split(w,np.cumsum(lengths[:-1])),residual


def basis():
    # Twice a signed rule is the sum of two main and two interaction terms.
    features=np.zeros((len(RULE),72))
    key=np.arange(len(RULE))
    a,b,c,s,t=RULE.T
    features[key,b]=features[key,8+8*np.minimum(a,b)+np.maximum(a,b)]=1-2*s
    features[key,c]=1-2*t
    features[key,8+8*np.minimum(a,c)+np.maximum(a,c)]=2*t-1
    return features


BASIS=basis()


def medoid(sets,weights=None):
    picks=[]
    for j,q in enumerate(sets):
        phi=BASIS[q]
        avg=phi.mean(0) if weights is None else weights[j]@phi
        picks.append(int(q[np.argmax(phi@avg)]))
    return picks
