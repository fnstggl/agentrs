"""Charge complete input words. Playback reuses the logged replies."""
import json
import sys
from .records import archive,read,measure,digest,canonical,require
from .port import OPEN,word,history,prices
from .design import orders,resolve


def sequence(b,submit):
    if b=='rival':
        from .rival import buy
    x,y,log = [],[],[]
    for n in range(32):
        info = {}
        if n<2:
            w = OPEN[n].copy()
        elif b=='resolve':
            w,info = resolve(x,y)
        elif b=='rival':
            w,info = buy([u.copy() for u in x],[v.copy() for v in y])
        else:
            w = orders()[b][n-2].copy()
        word(w)
        log.append(dict(before=digest(canonical([x,y,w,info])),work=info))
        y.append(submit(w.copy()))
        x.append(w.copy())
    history(x,y,32)
    return dict(x=x,y=y,log=log,sha=digest(canonical([x,y])),
                prices={str(n):prices(n) for n in (16,32)})


def collect(g,k,b):
    from .host import install,device
    d,fee = measure(sequence,b,device(install(g,k)))
    return dict(g=g,k=k,**d,cost=fee)


def replay(t,b):
    j = 0
    def reply(w):
        nonlocal j
        require(w==t['x'][j],'order mismatch')
        j += 1
        return t['y'][j-1].copy()
    result,cost = measure(sequence,b,reply)
    require(j==32 and all(canonical(t[k])==canonical(v) for k,v in result.items()),'precommit')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],replay=digest(canonical(result)),actions=0,cost=cost)


def goals(g,k):
    from .host import evaluate,install,goals
    def create():
        x = goals(g)
        e = install(g,k)
        return x,[evaluate(e,w) for w in x]
    (x,y),cost = measure(create)
    return dict(g=g,k=k,x=x,y=y,cost=cost)


if __name__=='__main__':
    b = sys.argv[1]
    stop = int(sys.argv[2]) if len(sys.argv)>2 else 0
    if b=='goals':
        archive(b,goals,stop)
    elif b.startswith('repeat-'):
        d = read('tapes-'+b[7:])
        archive(b,lambda g,k:replay(d[g,k],b[7:]),stop)
    else:
        archive('tapes-'+b,lambda g,k:collect(g,k,b),stop)
