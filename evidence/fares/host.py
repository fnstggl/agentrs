"""Travel simulator for acquisition and judging. Use absolute issue times."""
import numpy as np
from .records import RULES,require


def device(g,k):
    require(k in RULES,'rule')
    r=np.random.default_rng(g)
    b=int(r.integers(1,24))
    sign=1-2*int(r.integers(2))
    groups=sorted(sorted(row)for row in r.permutation(24).reshape(4,6).tolist())
    if k in RULES[:2]:
        return [0,0,[]],1 if k=='Keep' else -1
    if k=='Waiver':
        return [1,b,[]],sign
    return [2 if k=='Issue' else 3,0,groups],sign


def journey(spec,w):
    m,b,groups=spec
    total=now=0
    opened={}
    for token in w:
        i,delay=divmod(token,4)
        now+=delay+1
        if m<2:
            total+=int(m==0 or i!=b)
        else:
            ticket=next(j for j,u in enumerate(groups)if i in u)
            full=ticket not in opened or now-opened[ticket]>3
            total+=int(full)
            if full or m==3:
                opened[ticket]=now
        yield total


def answer(d,w):
    spec,sign=d
    return list(journey(spec,w))[-1]*sign


def noise(g):
    r=np.random.default_rng([61209,g])
    return ((r.random(32)<.10)*r.integers(1,9,size=32)).tolist()


def meter(d,e):
    s,q=d
    def reply(w,j):
        return q*((answer((s,1),w)+e[j])%9)
    return reply


def paths(g):
    r=np.random.default_rng([61210,g])
    a=4*r.integers(24,size=(256,12))+r.integers(1,5,size=(256,12))-1
    i=r.integers(24,size=(256,16))
    d=r.integers(1,4,size=(256,16))
    same=r.random((256,16))<.4
    for j in range(1,16):
        i[same[:,j],j]=i[same[:,j],j-1]
    return a.tolist(),(4*i+d-1).tolist()


def goals(g,k):
    d=device(g,k)
    return [(x,[answer(d,w) for w in x])for x in paths(g)]
