"""Paid observation schedules, progressive seals and acquisition replay."""
import sys
import numpy as np
from . import port,host
from .records import DESIGNS,FIRST,archive,canonical,digest,eligible,measure,require


def schedule(index,name):
    seed=[91023,DESIGNS.index(name),index]
    r=np.random.default_rng(seed)
    x=[w.copy()for w in port.OPEN]
    bins={'spread':[4]*8,'cover':[13]+[1]*6+[13],'entropy':[12,2,1,1,1,1,2,12]}
    while len(x)<32:
        if name in bins:
            b=np.repeat(np.arange(8),bins[name])
            u=r.permutation(b).tolist()
            x.append(u+u[:3])
        else:
            require(name in ('plain','paired'),'schedule')
            a=r.integers(8,size=35)
            x.append(a.tolist())
            if name=='paired':
                j=r.choice(31,5,replace=False)
                a[j]=(a[j]+4)%8
                x.append(a.tolist())
    return x,seed


def fixed(index,name,ask):
    x,seed=schedule(index,name)
    balance=0
    y,events=[],[]
    for j,w in enumerate(x):
        v=w[-4:]
        events.append(dict(n=j,before=digest(canonical([x[:j],y,w])),
                           forecast=[7-a if balance<0 else a for a in v],balance=balance))
        z=ask(w)
        y.append(z)
        balance+=sum(int(a==b)-int(7-a==b)for a,b in zip(v,z,strict=True))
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
        from .review.rival import buyer
        r=buyer(ask)
    else:
        r=fixed(index,name,ask)
    port.check(x,y)
    require(len(x)==len(r['events'])==32 and x==r['x'] and y==r['y'],'buyer')
    for j,h in enumerate(r['events']):
        require(h['before']==seals[j] and h['n']==j and len(h['forecast'])==4,'prior forecast')
    return dict(r,sha=digest(canonical([x,y])),seals=seals,moves=1184,resets=32,
                samples=1120,reads=32,replies=128)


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
