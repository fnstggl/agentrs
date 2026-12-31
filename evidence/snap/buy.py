"""Paid observation schedules, progressive seals and acquisition replay."""
import sys
import numpy as np
from . import port,host
from .records import DESIGNS,FIRST,archive,canonical,digest,eligible,measure,require


def schedule(index,name):
    seed=[45372,DESIGNS.index(name),index]
    r=np.random.default_rng(seed)
    x=[w.copy()for w in port.OPEN]
    for n in (14,16):
        if name=='plain':
            u=r.integers(256,size=(n,4))
        elif name=='cover':
            grid=np.arange(64)
            p=2*(grid%8+16*(grid//8))+r.integers(2,size=64)+16*r.integers(2,size=64)
            u=r.permutation(p)[:4*n].reshape(n,4)
        else:
            require(name=='local','design')
            a=r.integers(16,size=(n,2))
            v=[a]
            for d in r.integers(-3,4,size=(3,n,2)):
                v.append(np.clip(v[-1]+d,0,15))
            u=np.asarray(v)
            u=(u[:,:,0]+16*u[:,:,1]).T
        x.extend(u.tolist())
    return x,seed


def fixed(index,name,ask):
    x,seed=schedule(index,name)
    balance=0
    y,events=[],[]
    for w in x:
        base=[int(v%16>=8)for v in w]
        events.append(dict(forecast=[a^int(balance<0)for a in base],balance=balance))
        z=ask(w)
        y.append(z)
        balance+=sum(1 if u==a else -1 for u,a in zip(base,z,strict=True))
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
    if name=='active':
        from .active import buyer
        r=buyer(ask)
    elif name=='rival':
        from .review.solver import buyer
        r=buyer(ask)
    else:
        r=fixed(index,name,ask)
    port.check(x,y)
    require(len(x)==len(r['events'])==32 and x==r['x'] and y==r['y'],'buyer')
    return dict(r,sha=digest(canonical([x,y])),seals=seals,moves=448,resets=32,
                positions=128,coordinates=256,commits=128,reads=32,replies=128)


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
