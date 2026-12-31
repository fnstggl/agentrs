"""A complete purchase precedes any use of its outcomes."""
from random import Random
import sys
from . import host
from .interface import OPEN, history, invert, prices
from .records import BUYERS, measure, archive, digest, canonical, require


def totals(x,y):
    sign = invert(y)
    wins,tries = [0]*25,[0]*25
    for line,bits in zip(x,y,strict=True):
        for c,b in zip(line[1:],bits,strict=True):
            if c:
                wins[c] += b^sign
                tries[c] += 1
    return wins,tries


def query(name,i,x,y,rng):
    if name=='blind':
        return [rng.choice(range(1,25)) for _ in range(9)],{}
    if name=='triples':
        return rng.sample(range(1,25),3)*3,{}
    if name=='climb':
        if i<4:
            a,b = rng.sample(range(1,25),2)
            return [a,0,b,0,a,0,b,0,a],{}
        a,t = totals(x,y)
        scores = [2*w-n for w,n in zip(a,t)]
        return sorted(rng.sample(range(1,25),9),key=scores.__getitem__),dict(scores=scores)
    from .rival import buy_report
    return buy_report(x,y)


def acquire(name,g,k):
    x,y = [],[]
    ask = host.meter(host.world(g,k),g+100000)
    def buy():
        log = []
        rng = Random(382601+BUYERS.index(name))
        for i in range(32):
            if i<2:
                w = list(OPEN[i])
            else:
                w,work = query(name,i,[t.copy() for t in x],[t.copy() for t in y],rng)
                log.append(dict(before=digest(canonical([x,y,w,work])),work=work))
            b = ask(w)
            x.append(w.copy())
            y.append(b)
        return log
    log,cost = measure(buy)
    history(x,y,32)
    return dict(g=g,k=k,x=x,y=y,log=log,cost=cost,sha=digest(canonical([x,y])),
                prices={str(n):prices(n) for n in (16,32)})


def goalset(g,k):
    def go():
        env = host.world(g,k)
        x = host.goals(g)
        return x,[host.rates(env,w) for w in x]
    (x,p),cost = measure(go)
    return dict(g=g,k=k,x=x,p=p,cost=cost)


if __name__=='__main__':
    stage = sys.argv[1]
    stop = int(sys.argv[2]) if len(sys.argv)>2 else 0
    if stage=='goals':
        archive('goals',goalset,stop)
    else:
        require(stage in BUYERS,'unknown buyer')
        archive('tapes-'+stage,lambda g,k:acquire(stage,g,k),stop)
