"""Separate factorized median competitor. Only valid on the Repeat schedule."""
from .review.pair_cold import solve
from .compile import emit
from .records import read,archive,measure,total,canonical,digest,require


def unit(t):
    require(t['sha']==digest(canonical([t['x'],t['y']])),'tape')
    arms={}
    for n,tag in [(16,'direct'),(32,'direct-cold')]:
        x,y=t['x'][:n],t['y'][:n]
        (s,log),solver=measure(solve,x,y)
        v,compile_cost=measure(emit,s)
        arms[tag]=dict(v,cost=total(solver,compile_cost),prefix=digest(canonical([x,y])),work=log)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


if __name__=='__main__':
    tapes=read('buy-repeat')
    archive('direct-repeat',lambda g,k:unit(tapes[g,k]))
