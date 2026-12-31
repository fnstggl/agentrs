"""Paid observation schedules, progressive seals and acquisition replay."""
import sys
import numpy as np
from . import port,host
from .records import DESIGNS,FIRST,archive,canonical,digest,eligible,measure,require


def shaped(ids,kind):
    a,b,c,d,e=map(int,ids[:5])
    if kind=='pairs':
        return [4*a+3,4*b,4*c+3,4*d,4*c+3,4*d,4*e+3,4*e]
    if kind=='star':
        return [4*j+1 for j in (a,b,c,b,d,b,d,b)]
    require(kind in ('wide','dense'),'shape')
    shape=[0,4,8,1,4,8,13,17]if kind=='wide'else [0,5,8,0,12,4,9,0]
    return [4*int(ids[q//4])+q%4 for q in shape]


def schedule(index,name):
    seed=[61211,DESIGNS.index(name),index]
    r=np.random.default_rng(seed)
    x=[w.copy()for w in port.OPEN]
    if name=='plain':
        return x+r.integers(96,size=(30,8)).tolist(),seed
    require(name in ('pairs','star'),'design')
    x.append([1]*8)
    for j in range(29):
        kind='pairs'if name=='pairs'else ('star','wide','star','dense')[j%4]
        x.append(shaped(r.permutation(24),kind))
    return x,seed


def fixed(index,name,ask):
    x,seed=schedule(index,name)
    balance=0
    y,events=[],[]
    for j,w in enumerate(x):
        events.append(dict(n=j,before=digest(canonical([x[:j],y,w])),
                           forecast=8 if balance>=0 else -8,balance=balance))
        v=ask(w)
        y.append(v)
        balance+=v
    return dict(x=x,y=y,events=events,stream=seed)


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
        require(h['before']==seals[j] and h['n']==j and 'forecast'in h,'prior forecast')
    return dict(r,sha=digest(canonical([x,y])),seals=seals,moves=832,resets=32,
                routes=256,delays=256,commits=256,reads=32,replies=32)


def unit(g,k,name):
    d=host.device(g,k)
    t,b=measure(collect,g-FIRST,name,host.meter(d,host.noise(g)))
    def old(w,j):
        require(t['x'][j]==w,'replay diverged')
        return t['y'][j]
    z,c=measure(collect,g-FIRST,name,old)
    require(canonical(t)==canonical(z),'repeatability')
    return dict(t,g=g,k=k,cost=b,replay=c,extra_moves=0,ok=eligible(b))


if __name__=='__main__':
    for name in sys.argv[1:]:
        archive('buy-'+name,lambda g,k:unit(g,k,name))
