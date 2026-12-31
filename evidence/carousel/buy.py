"""Execute a paid experiment. The callback exposes only one reading per reset."""
import sys
import numpy as np
from . import port,host
from .records import archive,measure,digest,canonical,eligible,require,DESIGNS,FIRST


def fixed(index,name,ask):
    r=np.random.default_rng([824612,DESIGNS.index(name),index])
    x,y=[],[]
    def one(w):
        y.append(ask(w))
        x.append(w.copy())
    for w in port.OPEN:
        one(w.copy())
    for j in range(30):
        p=int(r.integers(13))
        t=name
        if t=='mixed':
            t='pulse' if j<=6 else 'pairs' if j<=18 else 'plain'
        if t=='plain':
            w=r.integers(8,size=5).tolist()
        elif t=='pulse':
            n=int(r.integers(1,6))
            w=[0]*(5-n)+[1+j%7]*n
        else:
            require(t=='pairs','design')
            a=1+j%6
            w=r.integers(a,a+2,size=5).tolist()
            while len(set(w))<2:
                w=r.integers(a,a+2,size=5).tolist()
        one(w+[p])
    return dict(x=x,y=y,events=[],stream=[824612,DESIGNS.index(name),index])


def collect(index,name,reply):
    x,y,seals=[],[],[]
    def ask(w):
        j=len(x)
        port.order(j,w)
        seals.append(digest(canonical([x,y,w])))
        x.append(w.copy())
        a=reply(w.copy(),j)
        y.append(a)
        return a
    if name=='rival':
        from .review.rival import buyer
        result=buyer(ask)
    elif name=='single':
        from .review.single import buyer
        result=buyer(ask)
    else:
        result=fixed(index,name,ask)
    port.check(x,y)
    require(len(x)==32 and x==result['x'] and y==result['y'],'caller')
    return dict(result,sha=digest(canonical([x,y])),seals=seals,moves=256,
                resets=32,broadcasts=160,sites=32,replies=32)


def unit(g,k,name):
    d=host.device(g,k)
    t,b=measure(collect,g-FIRST,name,lambda w,j:host.answer(d,w))
    def old(w,j):
        require(t['x'][j]==w,'replay diverged')
        return t['y'][j]
    z,c=measure(collect,g-FIRST,name,old)
    require(canonical(t)==canonical(z),'repeatability')
    return dict(t,g=g,k=k,cost=b,replay=c,extra_moves=0,ok=eligible(b))


if __name__=='__main__':
    for name in sys.argv[1:]:
        archive('buy-'+name,lambda g,k:unit(g,k,name))
