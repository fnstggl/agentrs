"""Order externally visible actions, seal every prefix and replay without redrawing."""
import sys
import numpy as np
from . import port,host
from .records import archive,measure,digest,canonical,eligible,require,DESIGNS,FIRST


def schedule(index,name):
    seed=[819259,DESIGNS.index(name),index]
    r=np.random.default_rng(seed)
    x=[w.copy() for w in port.OPEN]
    while len(x)<32:
        if name=='plain':
            x.append(r.integers(8192,size=6).tolist())
            continue
        require(name in ('cover','single'),'schedule')
        p=(len(x)-2)%8
        # Span all five output positions. Rotate the exception over repeated blocks.
        ids=r.permutation(5).tolist()+[(len(x)-2)//8]
        perm=r.permutation(5)
        drive=[sum(1<<int(perm[(t+k)%5]) for k in (0,2)) for t in range(5)]
        drive+=[int(r.choice([7,11,13,14,19,21,22,25,26,28]))]
        if (len(x)-2)//8%2:
            drive=[31-u for u in drive]
        if name=='single':
            mask=[1<<v for v in ids]
        else:
            mask=[31-(1<<v)-(1<<ids[(j+2)%5]) for j,v in enumerate(ids[:5])]+[31]
        x.append([1024*p+32*u+v for u,v in zip(drive,mask,strict=True)])
    return x,seed


def forecast(w,y):
    a,b=1.,0.
    if y:
        b=sum(y[0])/6
    if len(y)>=2:
        a=(y[1][-1]-b)/40
    return [8*a*((u>>5)&u&31).bit_count()+b for u in w]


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
    if name=='rival':
        from .review.rival import buyer
        result=buyer(ask)
    elif name=='active':
        from .active import buyer
        result=buyer(ask)
    else:
        result=fixed(index,name,ask)
    port.check(x,y)
    require(len(x)==32 and x==result['x'] and y==result['y'],'caller')
    return dict(result,sha=digest(canonical([x,y])),seals=seals,moves=448,resets=32,
                drives=192,masks=192,reads=32,presets=192,binary=1920,replies=192)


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
