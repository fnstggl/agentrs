"""Issue and seal each trial before reading both destinations."""
import sys
import numpy as np
from . import host,port
from .records import (FIRST,DESIGNS,measure,digest,canonical,require,eligible,read,archive)


def script(g,name):
    r=np.random.default_rng([351119+DESIGNS.index(name),g-FIRST])
    def random_page():
        root=0 if name=='isolate' else int(r.integers(4))
        if name=='plain':
            return [root]+r.integers(4,size=24).tolist()
        return [root]+[v for _ in range(6)for v in r.permutation(4).tolist()]
    for i in range(32):
        if i<2:
            yield port.info(i)
        elif name=='isolate':
            yield port.pulse() if i==2 else [[0]+port.IDENTITY,random_page()]
        else:
            yield [random_page(),random_page()]


def buy(g,k,name):
    d=host.device(g,k)
    x,y,seals=[],[],[]
    for i,word in enumerate(script(g,name)):
        port.order(i,word)
        seals.append(digest(canonical([x,y,word])))
        x.append(word)
        y.append(host.answer(d,word))
    port.check(x,y)
    return dict(g=g,k=k,x=x,y=y,seals=seals,sha=digest(canonical([x,y])),
                moves=1696,fields=1600,replies=64,resets=32)


def unit(g,k,name):
    v,c=measure(buy,g,k,name)
    w,m=measure(buy,g,k,name)
    require(v==w,'replay')
    return dict(v,cost=c,replay=m,extra_moves=0,ok=eligible(c))


if __name__=='__main__':
    for schedule in sys.argv[1:]:
        archive('buy-'+schedule,lambda g,k:unit(g,k,schedule))
