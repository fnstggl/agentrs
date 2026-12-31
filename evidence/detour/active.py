"""Issue the independent buyer's orders on the public port, then replay from reset."""
from itinerary import port
from . import host
from .review.rival import buyer
from .records import measure,archive,require,canonical,digest,eligible


def collect(reply):
    x,y,seals=[],[],[]
    def ask(word):
        port.order(len(x),word)
        seals.append(digest(canonical([x,y,word])))
        obs=reply(word,len(x))
        x.append(word)
        y.append(obs)
        return obs.copy()
    trace=buyer(ask)
    port.check(x,y)
    require(len(x)==32 and x==trace['x'] and y==trace['y'],'exact history')
    require(seals==[z['before'] for z in trace['events']],'pre-reply order')
    return dict(trace,seals=seals,sha=digest(canonical([x,y])),moves=1696,fields=1600,
                replies=64,resets=32)


def unit(g,k):
    d=host.device(g,k)
    a,c=measure(collect,lambda w,i:host.answer(d,w))
    def recorded(w,i):
        require(a['x'][i]==w,'replay order')
        return a['y'][i].copy()
    b,r=measure(collect,recorded)
    require(a==b,'replay')
    return dict(a,g=g,k=k,cost=c,replay=r,extra_moves=0,ok=eligible(c))


if __name__=='__main__':
    archive('buy-rival',unit)
