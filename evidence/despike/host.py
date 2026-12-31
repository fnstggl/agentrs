"""Local median instrument. Predictions and probes cannot import this file."""
import numpy as np
from .records import require,RULES


def device(g,k):
    require(k in RULES,'rule')
    r=np.random.default_rng(g)
    age=int(r.integers(1,32))
    rev=int(r.integers(2))
    ages=r.permutation(32)[:15].tolist()
    if k in RULES[:2]:
        return [[0]],int(k=='Reverse')
    if k=='Lag':
        return [[age]],rev
    width=5 if k=='Wide' else 3
    return sorted(sorted(ages[i:i+width])for i in range(0,15,width)),rev


def med(values):
    return sorted(values)[len(values)//2]


def answer(d,w):
    groups,rev=d
    out=[]
    for t in range(31,len(w)):
        v=med([med([w[t-j]for j in a])for a in groups])
        out.append(7-v if rev else v)
    return out


def noise(g):
    r=np.random.default_rng([91021,g])
    return ((r.random((32,4))<.05)*r.integers(1,8,size=(32,4))).tolist()


def meter(d,e):
    def reply(w,j):
        return [(a+b)%8 for a,b in zip(answer(d,w),e[j],strict=True)]
    return reply


def paths(g):
    r=np.random.default_rng([91022,g])
    a,b=[r.integers(8,size=(64,63))for _ in range(2)]
    c=r.random((64,63))<.65
    for j in range(1,63):
        b[c[:,j],j]=b[c[:,j],j-1]
    return a.tolist(),b.tolist()


def goals(g,k):
    d=device(g,k)
    return [(x,[answer(d,w)for w in x])for x in paths(g)]
