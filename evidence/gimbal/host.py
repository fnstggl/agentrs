"""Judge motions with explicit signed columns. Independent of the program tables."""
from itertools import permutations,product
import numpy as np
from .records import require,RULES


def catalog():
    for p in permutations(range(3)):
        parity=sum(a>b for i,a in enumerate(p) for b in p[i+1:])%2
        for a,b,c in product((1,-1),repeat=3):
            if (-1)**parity*a*b*c==1:
                yield tuple((u+1)*v for u,v in zip(p,(a,b,c)))


COLUMNS=tuple(catalog())


def apply(u,v):
    return tuple(u[a-1] if a>0 else -u[-a-1] for a in v)


def device(g,k):
    require(k in RULES,'device')
    if k in RULES[:2]:
        return [0,[],[],[]],(-1. if k=='Code' else 1.),0.
    r=np.random.default_rng(g)
    p=r.integers(24,size=12).tolist()
    f=r.integers(2,size=12).tolist()
    c=r.integers(2,size=12).tolist()
    gain=r.uniform(.90,1.10)*(1-2*int(r.integers(2)))
    m=RULES.index(k)-1
    return [m,p,f if m>=2 else [],c if m==3 else []],gain,r.uniform(-.3,.3)


def reference(d):
    return d[0]


def evolve(s,w):
    m,p,f,c=s
    u=COLUMNS[0]
    latch=0
    for x in w:
        k,sensor=divmod(x,9)
        if k:
            a=COLUMNS[p[k-1] if m else k]
            if m<2:
                u=a
            else:
                u=apply(a,u) if f[k-1]^latch else apply(u,a)
                if c:
                    latch^=c[k-1]
        i,j=divmod(sensor,3)
        yield int(u[j]==i+1)-int(u[j]==-i-1),u,latch


def answer(d,w):
    s,a,b=d
    return [a*v+b for v,_,_ in evolve(s,w)]


def noise(g):
    return np.random.default_rng([944630,g]).normal(0,.32,size=(32,8)).tolist()


def meter(d,e):
    def reply(w,j):
        return [z+a for z,a in zip(answer(d,w),e[j],strict=True)]
    return reply


def goals(g,k):
    d=device(g,k)
    r=np.random.default_rng([944631,g])
    out=[]
    for n in (12,16):
        x=r.integers(117,size=(64,n)).tolist()
        out.append((x,[answer(d,w)for w in x]))
    return out
