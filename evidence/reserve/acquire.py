"""Charge one complete reservation word before revealing any of its decisions."""
import sys
from random import Random
from .port import OPEN,history,prices,request
from .records import FIRST,archive,digest,measure,canonical,require

FIXED = ('uniform','distinct','doubled')
INVESTIGATORS = ('two','one','blind','shuffle')


def order(name,r):
    if name=='uniform':
        return [r.randint(1,24) for _ in range(14)]
    if name=='distinct':
        return r.sample(range(1,25),14)
    if name=='doubled':
        return [i for i in r.sample(range(1,25),7) for _ in range(2)]
    raise ValueError(name)


def sequence(name,ask,history_number=None):
    x,y,log = [],[],[]
    if name in FIXED:
        r = Random(400601+FIXED.index(name))
    elif name=='rival':
        from .rival import buy
    elif name=='mix':
        from .review.mix import buy
    elif name=='atlas':
        from .atlas import buy
    elif name in INVESTIGATORS:
        from .inquiry import INITIAL,choose,candidates,recover
        from .value import load
        require(history_number in range(8),'prior')
        theta = load(history_number)
        if name!='blind':
            params,_ = recover(history_number,'real',12)
    else:
        raise ValueError(name)
    for n in range(32):
        info = {}
        if n<2:
            w = OPEN[n].copy()
        elif name in FIXED:
            w = order(name,r)
        elif name in INVESTIGATORS:
            if n==2:
                w = INITIAL.copy()
            elif name=='blind':
                score = theta['blind'][int(n>=10)].tolist()
                options = candidates(n,24)
                index = score.index(max(score))
                w = [next(options) for _ in range(4)][index]
                info = dict(prior=theta['sha'],values=score,index=index,offered=4)
            else:
                w,info = choose(x,y,24,params,theta,name)
        else:
            w,info = buy([w.copy() for w in x],[v.copy() for v in y])
        request(w)
        log.append(dict(before=digest(canonical([x,y,w,info])),work=info))
        y.append(ask(w))
        x.append(w.copy())
    history(x,y,32)
    return dict(x=x,y=y,sha=digest(canonical([x,y])),log=log,
                prices={str(n):prices(n) for n in (16,32)})


def paid(g,k,b):
    from .host import device,world
    row,fee = measure(sequence,b,device(world(g,k)),g-FIRST)
    return dict(g=g,k=k,cost=fee,**row)


def goalset(g,k):
    from .host import goals,world,evaluate
    def calculate():
        x = goals(g)
        env = world(g,k)
        return x,[evaluate(env,w) for w in x]
    (x,y),cost = measure(calculate)
    return dict(g=g,k=k,x=x,y=y,cost=cost)


if __name__=='__main__':
    b = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv)>2 else 0
    if b=='goals':
        archive('goals',goalset,n)
    else:
        require(b in (*FIXED,'mix','rival','atlas',*INVESTIGATORS),'buyer')
        archive('tapes-'+b,lambda g,k:paid(g,k,b),n)
