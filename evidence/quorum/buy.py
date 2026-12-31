"""Blind schedules and shared callback log. No assignment passes to an investigator."""
import sys
import numpy as np
from . import port,host
from .records import archive,measure,digest,canonical,eligible,require,DESIGNS,FIRST

PALEY=[1477,907,1814,1581,1115,183,366,732,1464,881,1762]


def fixed(index,name,ask):
    seed=[341165,DESIGNS.index(name),index]
    r=np.random.default_rng(seed)
    require(name in ('balanced','plain','sparse','code'),'schedule')
    x=[]
    y=[]
    events=[]
    w=port.OPEN+(PALEY if name=='code' else [])
    pool=list(range(1,4095))
    if name!='plain':
        pool=[v for v in pool if v.bit_count()==(3 if name=='sparse' else 6)]
    for a in r.permutation(pool).tolist():
        if a not in w and a^4095 not in w:
            w.append(a)
        if len(w)==32:
            break
    for a in w:
        # Literal forecast available also to the simpler investigators.
        events.append([a,a^(y[0] if y else 0)])
        y.append(ask(a))
        x.append(a)
    return dict(x=x,y=y,events=events,stream=seed)


def collect(index,name,reply):
    x,y,seals=[],[],[]
    def ask(w):
        j=len(x)
        port.order(j,w)
        seals.append(digest(canonical([x,y,w])))
        x.append(w)
        a=reply(w,j)
        y.append(a)
        return a
    if name=='rival':
        from .review.rival import buyer
        result=buyer(ask)
    elif name=='active':
        from .search import buyer
        result=buyer(ask)
    else:
        result=fixed(index,name,ask)
    port.check(x,y)
    require(len(x)==32 and x==result['x'] and y==result['y'],'caller')
    return dict(result,sha=digest(canonical([x,y])),seals=seals,moves=192,resets=32,
                pulses=64,loads=64,replies=32,input_bits=384,output_bits=384)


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
