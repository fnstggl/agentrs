"""A reset, three offers and one terminal read. Replay never buys more replies."""
import sys
import numpy as np
from itertools import combinations
from . import port,host
from .records import measure,archive,require,canonical,digest,eligible,FIRST,DESIGNS


def blind(i,name,ask):
    r=np.random.default_rng([475912+DESIGNS.index(name),i])
    x,y=[],[]
    for v in ([1]*3,[2]*3,[1,1,255],[2,2,255]):
        y.append(ask(v))
        x.append(v)
    if name=='pairs':
        pairs=[(1<<j)+(1<<k) for j,k in combinations(range(8),2)]
        deck=r.permutation(pairs).tolist()
    for j in range(28):
        v=r.integers(1,256,size=2).tolist()
        if name=='pairs':
            v.append(deck[j])
        elif name=='wide':
            v.append(sum(1<<int(k) for k in r.choice(8,int(r.integers(2,6)),replace=False)))
        else:
            require(name=='plain','blind')
            v.append(int(r.integers(1,256)))
        y.append(ask(v))
        x.append(v)
    return dict(x=x,y=y,events=[],work=dict(draw=name,index=i))


def collect(i,name,reply):
    x,y,seals=[],[],[]
    def ask(word):
        port.order(len(x),word)
        seals.append(digest(canonical([x,y,word])))
        obs=reply(word,len(x))
        x.append(word.copy())
        y.append(obs)
        return obs.copy()
    if name=='breadth':
        from .review.flow import buyer
        trace=buyer(ask)
    elif name=='rival':
        from .review.rival import buyer
        trace=buyer(ask)
    else:
        trace=blind(i,name,ask)
    port.check(x,y)
    require(len(x)==32 and x==trace['x'] and y==trace['y'],'history')
    return dict(trace,seals=seals,sha=digest(canonical([x,y])),moves=160,fields=768,
                replies=256,resets=32)


def unit(g,k,name):
    d=host.device(g,k)
    a,c=measure(collect,g-FIRST,name,lambda w,i:host.answer(d,w))
    def recorded(w,i):
        require(a['x'][i]==w,'replay order')
        return a['y'][i].copy()
    b,r=measure(collect,g-FIRST,name,recorded)
    require(a==b,'replay')
    return dict(a,g=g,k=k,cost=c,replay=r,extra_moves=0,ok=eligible(c))


if __name__=='__main__':
    for name in sys.argv[1:]:
        archive('buy-'+name,lambda g,k:unit(g,k,name))
