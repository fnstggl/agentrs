"""Tiny complete Bayesian design with three strokes, two slots, +/- display."""
from collections import Counter
from itertools import combinations,product
from math import gcd
import json
import numpy as np

if __package__:
    from .noisy_ceiling import score
else:
    from noisy_ceiling import score


def response(world,word):
    pairs,law,sign=world
    return tuple(sign*v for v in score(word,pairs,law))


def compressed(worlds,orders):
    # Coalesce output vectors only up to a common integer column factor.
    likelihood={}
    for i,w in enumerate(worlds):
        clean=tuple(x for word in orders for x in response(w,word))
        for z in product((-1,0,1),repeat=len(clean)):
            y=tuple(a+b for a,b in zip(clean,z))
            likelihood.setdefault(y,[0]*len(worlds))[i]=1<<z.count(0)
    masses=Counter()
    for v in likelihood.values():
        divisor=gcd(*v)
        masses[tuple(x//divisor for x in v)]+=divisor
    mat=np.array(list(masses),dtype=np.float64)
    w=np.array(list(masses.values()),dtype=np.float64)
    if not np.all(w@mat==4**(3*len(orders))):
        raise ArithmeticError('measurement normalization')
    return mat,w


def goals(worlds):
    # Fresh words of length four, same copy probability.
    hist=Counter()
    for w in product(range(3),repeat=4):
        weight=1
        for x,y in zip(w,w[1:]):
            weight*=7 if x==y else 4
        for values in zip(*(response(m,w) for m in worlds)):
            hist[values]+=weight
    den=4*3*15**3
    if sum(hist.values())!=den:
        raise ArithmeticError('goal normalization')
    mat=np.array(list(hist))
    indicator=np.eye(5)[mat+2].transpose(1,0,2).reshape(len(worlds),-1)
    return indicator,np.array(list(hist.values()),dtype=np.float64),den


def report():
    choices=list(combinations(range(3),2))
    worlds=list(product(product(choices,repeat=2),(0,1),(-1,1)))
    menu=list(product(range(3),repeat=3))
    distinct=len({tuple(response(w,u) for u in menu) for w in worlds})
    obs,m=compressed(worlds,[(0,)*3,(1,)*3])
    goals_mat,weights,gden=goals(worlds)
    def pay(x):
        # All nonnegative integer sums are <= 36*4^9*40500 < 2^39.
        tick=(x@goals_mat).reshape(len(x),-1,5).max(axis=2)@weights
        return np.stack([x.max(axis=1),tick],axis=1)
    d0=len(worlds)*4**6
    out=dict(worlds=len(worlds),distinct=distinct,open_rays=len(obs),menu=len(menu))
    first=m@pay(obs)
    future=[]
    for word in menu:
        mat,v=compressed(worlds,[word])
        values=pay((obs[:,None,:]*mat[None,:,:]).reshape(-1,len(worlds)))
        future.append((values.reshape(len(obs),len(mat),2)*v[None,:,None]).sum(axis=1))
    future=np.stack(future)
    for j,name in enumerate(('exact','tick')):
        den=d0*64*(gden if j else 1)
        pre=int(first[j])*64
        fixed=future[:,:,j]@m
        post=int(m@future[:,:,j].max(axis=0))
        pick=int(fixed.argmax())
        if not pre<=int(fixed[pick])<=post<=den:
            raise ArithmeticError('policy ordering')
        out[name]=dict(denominator=den,opening=pre,best_fixed=int(fixed[pick]),
                      fixed_word=menu[pick],adaptive=post,
                      quality=[pre/den,fixed[pick]/den,post/den])
    return out


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
