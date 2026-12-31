"""Sealed eight-command openings, scan, mixed, and progressive designs."""
import sys
import numpy as np
from . import port,host
from .compile import READ
from .records import archive,measure,digest,canonical,eligible,require,DESIGNS,FIRST


def schedule(index,name):
    seed=[791456,DESIGNS.index(name),index]
    r=np.random.default_rng(seed)
    x=[w.copy()for w in port.OPEN]
    if name=='cover':
        for i in range(1,13):
            w=r.permutation(9)[:8].tolist()
            w[0]+=9*i
            x.append(w)
    elif name=='step':
        for k in range(2,13):
            u=[k,0,0,1,k,1,1,k]
            x.append((9*np.array(u)+r.permutation(9)[:8]).tolist())
    else:
        require(name=='plain','fixed')
    x+=r.integers(117,size=(32-len(x),8)).tolist()
    return x,seed


def forecast(w,y):
    a,b=1.,0.
    if y:
        b=sum(y[0][i]for i in (1,2,3,5,6))/5
        a=sum(y[0][i]for i in (0,4,7))/3-b
    p=0
    result=[]
    for v in w:
        p=v//9 or p
        result.append(float(READ[p,v%9]*a+b))
    return result


def fixed(index,name,ask):
    x,stream=schedule(index,name)
    y,events=[],[]
    for w in x:
        events.append(forecast(w,y))
        y.append(ask(w))
    return dict(x=x,y=y,events=events,stream=stream)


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
    if name=='probe':
        from .review.probe import buyer
        result=buyer(ask)
    elif name=='rival':
        from .review.rival import buyer
        result=buyer(ask)
    elif name=='active':
        from .active import buyer
        result=buyer(ask)
    else:
        result=fixed(index,name,ask)
    port.check(x,y)
    require(len(x)==32 and x==result['x'] and y==result['y'],'caller')
    return dict(result,sha=digest(canonical([x,y])),seals=seals,moves=576,resets=32,
                keys=256,sensors=256,reads=32,replies=256)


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
