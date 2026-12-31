"""Paid transcript collection and action replay."""
import sys
import numpy as np
from .records import (FIRST,DESIGNS,digest,canonical,require,archive,read,measure,eligible)
from . import port,pair


def play(name,ask,seed):
    require(name in DESIGNS,'buyer')
    if name in ('pair','one'):
        return pair.buy(ask,name=='one')
    if name=='block':
        from .review.rival import active
        return active(ask)
    rng=np.random.default_rng(seed if name=='plain' else 141008)
    x,y,events=[],[],[]
    for j in range(32):
        if j<2:
            v=port.OPEN[j]
        elif name=='plain':
            v=rng.integers(48,size=32).tolist()
        else:
            v=rng.permutation(48)[:32].tolist()
        events.append(dict(before=digest(canonical([x,y,v]))))
        x.append(v.copy())
        y.append(ask(v.copy()))
    return dict(x=x,y=y,events=events,work=dict(adapt=0))


def acquire(g,k,name):
    from . import host
    spec,h=host.device(g,k)
    x,y=[],[]
    def ask(v):
        port.check(v,len(x))
        x.append(v.copy())
        y.append(host.report(spec,h,v))
        return y[-1].copy()
    z=play(name,ask,93104+g-FIRST)
    require(x==z['x'] and y==z['y'] and len(x)==32,'tape')
    return dict(z,sha=digest(canonical([x,y])),orders=32,keys=968,replies=968,moves=1032)


def replay(t,name):
    steps=[]
    def ask(v):
        i=len(steps)
        port.check(v,i)
        require(v==t['x'][i],'different purchase')
        steps.append(i)
        return t['y'][i].copy()
    z=play(name,ask,93104+t['g']-FIRST)
    require(len(steps)==32 and all(t[m]==v for m,v in z.items()),'acquisition path')
    return digest(canonical(z))


def run(name):
    def do(g,k):
        z,fee=measure(acquire,g,k,name)
        return dict(z,g=g,k=k,cost=fee,ok=eligible(fee))
    archive('buy-'+name,do)
    data=read('buy-'+name)
    def check(g,k):
        t=data[g,k]
        z,c=measure(replay,t,name)
        return dict(g=g,k=k,sha=t['sha'],trace=z,cost=c,additional_moves=0)
    archive('check-'+name,check)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
