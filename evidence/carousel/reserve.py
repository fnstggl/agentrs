"""Acquire independent diagnostic installations. No access to them during training."""
import sys
from . import buy,host,port
from .review import rival
from .records import archive,measure,require,canonical,digest,eligible


class Complete(Exception):
    pass


def sixteen(reply):
    x,y,seals=[],[],[]
    def ask(w):
        port.order(len(x),w)
        seals.append(digest(canonical([x,y,w])))
        a=reply(w,len(x))
        x.append(w.copy())
        y.append(a)
        if len(x)==16:
            raise Complete
        return a
    try:
        rival.buyer(ask)
    except Complete:
        pass
    require(len(x)==16,'deadline')
    port.check(x,y)
    return dict(x=x,y=y,seals=seals,sha=digest(canonical([x,y])))


def short(g,k):
    d=host.device(g+1000,k)
    t,c=measure(sixteen,lambda w,j:host.answer(d,w))
    def old(w,j):
        require(w==t['x'][j],'replay')
        return t['y'][j]
    r,b=measure(sixteen,old)
    require(r==t,'replay')
    return dict(t,g=g,k=k,installation=g+1000,cost=c,replay=b,ok=eligible(c),
                moves=128,extra_moves=0,resets=16,broadcasts=80,sites=16,replies=16)


def delayed(g,k):
    t=buy.unit(g+2000,k,'rival')
    return dict(t,installation=g+2000,g=g)


if __name__=='__main__':
    for m in sys.argv[1:]:
        archive('buy-'+m,{'late':delayed,'reuse':short}[m])
