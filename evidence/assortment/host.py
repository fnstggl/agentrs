"""Only the last tally is displayed. Individual choices are private to the simulator."""
import numpy as np
from .records import RULES,require


def device(g,k):
    require(k in RULES,'law')
    rng=np.random.default_rng(g)
    ranks=[rng.permutation(8).tolist() for _ in range(6)]
    shift=int(rng.integers(8))
    if k in ('Keep','Code'):
        ranks=[list(range(8)) for _ in range(6)]
        shift=int(k=='Code')
    elif k=='Single':
        ranks=[ranks[0].copy() for _ in range(6)]
    return dict(law=k,ranks=ranks,shift=shift)


def reference(d):
    return [int(d['law']=='Sticky'),[v.copy() for v in d['ranks']]]


def answer(d,x):
    chosen=[None]*len(d['ranks'])
    for mask in x:
        offer={j for j in range(8) if int(mask)&(1<<j)}
        for seat,rank in enumerate(d['ranks']):
            if d['law']!='Sticky' or chosen[seat] not in offer:
                chosen[seat]=min(offer,key=rank.index)
    return [chosen.count((i-d['shift'])%8) for i in range(8)]


def pages(g):
    r=np.random.default_rng([712350,g])
    def subset():
        return sum(1<<int(i) for i in r.choice(8,int(r.integers(2,5)),replace=False))
    return np.array([[subset() for _ in range(6)] for _ in range(128)]
                    +r.integers(1,256,size=(128,6)).tolist())


def goals(g,k):
    d=device(g,k)
    x=pages(g)
    return x,np.array([answer(d,row) for row in x])
