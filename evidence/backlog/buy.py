"""Calibrate against fresh noise. Save each word before allowing the read."""
import sys
import numpy as np
from . import port
from .records import (FIRST,DESIGNS,archive,read,measure,require,
                      canonical,digest,eligible)


def play(name,ask,seed):
    require(name in DESIGNS,'schedule')
    if name in ('active','corrected'):
        import os
        require(os.getenv('BACKLOG_RIVAL_LIB')==('work/.cache/backlog/reset.so'
               if name=='corrected' else None),'buyer build')
        from .review.rival import active
        return active(ask)
    x,y,events=[],[],[]
    r=np.random.default_rng(seed if name=='plain' else 130002)
    for i in range(32):
        if i<2:
            w=port.OPEN[i].copy()
        elif name=='plain':
            w=r.integers(28,size=12).tolist()
        elif name=='repeat':
            w=[2*((i-2)%13+1)+1]*12
        else:
            sites=r.permutation(13)[:12]+1
            w=(2*sites+r.integers(2,size=12)).tolist()
        events.append(dict(before=digest(canonical([x,y,w]))))
        z=ask(w.copy())
        x.append(w)
        y.append(z)
    return dict(x=x,y=y,events=events,work=dict(draws=32))


def acquire(g,k,name):
    from . import host
    d=host.device(g,k)
    errors=host.noise(g)
    x,y,seals=[],[],[]
    def ask(w):
        i=len(x)
        port.order(w,i)
        seals.append(digest(canonical([x,y,w])))
        x.append(w.copy())
        y.append(host.execute(d,w,errors[i])[0])
        return y[-1].copy()
    t=play(name,ask,558202+g-FIRST)
    port.history(x,y)
    require(x==t['x'] and y==t['y'] and len(t['events'])==len(x)==32,'orders')
    return dict(t,sha=digest(canonical([x,y])),moves=448,orders=32,fields=768,keys=384,replies=384,seals=seals)


def replay(t,name):
    x,y=[],[]
    def ask(w):
        i=len(x)
        port.order(w,i)
        require(w==t['x'][i] and digest(canonical([x,y,w]))==t['seals'][i],'proposal')
        x.append(w.copy())
        y.append(t['y'][i].copy())
        return y[-1].copy()
    z=play(name,ask,558202+t['g']-FIRST)
    require(len(x)==32 and all(t[k]==v for k,v in z.items()),'replay')
    return digest(canonical(z))


def run(name):
    def unit(g,k):
        v,c=measure(acquire,g,k,name)
        return dict(v,g=g,k=k,cost=c,ok=eligible(c))
    archive('buy-'+name,unit)
    t=read('buy-'+name)
    def check(g,k):
        b=t[g,k]
        v,c=measure(replay,b,name)
        return dict(g=g,k=k,sha=b['sha'],trace=v,cost=c,additional_moves=0)
    archive('check-'+name,check)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
