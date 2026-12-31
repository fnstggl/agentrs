"""Independent page formatter and judge. No fitting or action selection."""
import numpy as np
from .records import RULES,require


def device(g,k):
    require(k in RULES,'rule')
    r=np.random.default_rng(g)
    b=int(r.integers(1,28))
    sign=int(r.integers(2))
    groups=sorted(sorted(row)for row in r.permutation(28).reshape(4,7).tolist())
    if k in RULES[:2]:
        return [0,0,[]],int(k=='Reverse')
    if k=='Marker':
        return [1,b,[]],sign
    return [2 if k=='Neighbor'else 3,0,groups],sign


def format_pages(spec,word):
    # Work with an explicit list of blocks on the last page.
    mode,b,groups=spec
    used=0
    page=[]
    for block in word:
        i,h=block//8,block%8+1
        gap=0
        if page:
            if mode==1:
                gap=4*int(i==b)
            elif mode>=2:
                j=page[-1]if mode==2 else page[0]
                gap=4*int(not any(i in g and j in g for g in groups))
        new=int(used+h+gap>12)
        if new:
            page=[]
            used=0
            gap=0
        used+=h+gap
        page.append(i)
        yield new,used,page[0]


def answer(d,w):
    s,c=d
    return [q^c for q,_,_ in format_pages(s,w)]


def noise(g):
    return (np.random.default_rng([33079,g]).random((32,6))<.05).astype(int).tolist()


def meter(d,e):
    def reply(w,j):
        return [a^b for a,b in zip(answer(d,w),e[j],strict=True)]
    return reply


def paths(g):
    r=np.random.default_rng([33080,g])
    a,b=[r.integers(224,size=(128,24))for _ in range(2)]
    same=r.random((128,24))<.60
    for j in range(1,24):
        rows=same[:,j]
        b[rows,j]=8*(b[rows,j-1]//8)+b[rows,j]%8
    return a.tolist(),b.tolist()


def goals(g,k):
    d=device(g,k)
    return [(x,[answer(d,w)for w in x])for x in paths(g)]
