"""Paid observation schedules, progressive seals and acquisition replay."""
import sys
import numpy as np
from . import port,host
from .records import DESIGNS,FIRST,archive,canonical,digest,eligible,measure,require


def law(i,j):
    return [8*t+h-1 for t,h in zip((i,j,i,i,i,j),(6,3,4,1,1,7),strict=True)]


def schedule(index,name):
    seed=[33081,DESIGNS.index(name),index]
    r=np.random.default_rng(seed)
    x=[u.copy()for u in port.OPEN]
    for n in (14,16):
        if name=='plain':
            x.extend(r.integers(224,size=(n,6)).tolist())
            continue
        if name=='pairs':
            a,b,c,d=map(int,r.choice(28,4,replace=False))
            x.extend((law(a,b),law(c,d)))
            n-=2
        else:
            require(name=='cover','design')
        q=np.concatenate([r.permutation(28)for _ in range(4)])[:6*n].reshape(n,6)
        for u in q:
            z=np.array([0,7]*3)if name=='pairs'else r.permutation([0,1,2,5,6,7])
            x.append((8*u+z).tolist())
    return x,seed


def default(w):
    level=0
    result=[]
    for q in w:
        h=q%8+1
        overflow=int(h+level>12)
        result.append(overflow)
        level=h if overflow else level+h
    return result


def fixed(index,name,ask):
    x,seed=schedule(index,name)
    balance=0
    y,events=[],[]
    for j,w in enumerate(x):
        v=default(w)
        events.append(dict(n=j,before=digest(canonical([x[:j],y,w])),
                           forecast=[a^int(balance<0)for a in v],balance=balance))
        z=ask(w)
        y.append(z)
        balance+=sum(1 if a==b else -1 for a,b in zip(v,z,strict=True))
    return dict(x=x,y=y,events=events,stream=seed)


def collect(index,name,reply):
    x,y,seals=[],[],[]
    def ask(w):
        j=len(x)
        port.order(j,w)
        seals.append(digest(canonical([x,y,w])))
        x.append(w.copy())
        a=reply(w.copy(),j)
        y.append(a.copy())
        return a
    if name=='distinct':
        from .dedup import buyer
        r=buyer(ask)
    elif name=='active':
        from .active import buyer
        r=buyer(ask)
    elif name=='rival':
        from .review.rival import buyer
        r=buyer(ask)
    else:
        r=fixed(index,name,ask)
    port.check(x,y)
    require(len(x)==len(r['events'])==32 and x==r['x'] and y==r['y'],'buyer')
    for j,h in enumerate(r['events']):
        require(h['before']==seals[j] and h['n']==j and len(h['forecast'])==6,'prior forecast')
    return dict(r,sha=digest(canonical([x,y])),seals=seals,moves=640,resets=32,
                styles=192,heights=192,placements=192,reads=32,replies=192)


def unit(g,k,name):
    d=host.device(g,k)
    t,b=measure(collect,g-FIRST,name,host.meter(d,host.noise(g)))
    def old(w,j):
        require(t['x'][j]==w,'replay diverged')
        return t['y'][j].copy()
    z,c=measure(collect,g-FIRST,name,old)
    require(canonical(t)==canonical(z),'repeatability')
    return dict(t,g=g,k=k,cost=b,replay=c,extra_moves=0,ok=eligible(b))


if __name__=='__main__':
    for name in sys.argv[1:]:
        archive('buy-'+name,lambda g,k:unit(g,k,name))
