"""Buy tapes before induction. Do not give the solver the source or tape seed."""
import sys
from . import host
from .interface import OPEN, history, prices
from .design import design
from .records import archive, measure, digest, canonical, require, BUYERS


def acquire(policy, g, k):
    x,y = [],[]
    ask = host.meter(host.world(g,k),g+100000)
    def buy():
        log = []
        schedule = design(policy) if policy in BUYERS[:3] else None
        for i in range(32):
            if schedule is not None:
                w = schedule[i]
            elif i<2:
                w = list(OPEN[i])
            else:
                from .rival import buy_report
                w,report = buy_report([a.copy() for a in x],[b.copy() for b in y])
                log.append(dict(before=digest(canonical([x,y,w,report])),work=report))
            reply = ask(w)
            x.append(w.copy())
            y.append(reply)
        return log
    log,cost = measure(buy)
    history(x,y,32)
    return dict(g=g,k=k,x=x,y=y,log=log,cost=cost,sha=digest(canonical([x,y])),
                prices={str(n):prices(n) for n in (16,32)})


def goalset(g,k):
    def compute():
        env = host.world(g,k)
        x = host.goals(g)
        return x,[host.rates(env,w) for w in x]
    (x,p),cost = measure(compute)
    return dict(g=g,k=k,x=x,p=p,cost=cost)


if __name__=='__main__':
    name = sys.argv[1]
    stop = int(sys.argv[2]) if len(sys.argv)>2 else 0
    if name=='goals':
        archive(name,goalset,stop)
    else:
        require(name in BUYERS,'buyer')
        archive('tapes-'+name,lambda g,k:acquire(name,g,k),stop)
