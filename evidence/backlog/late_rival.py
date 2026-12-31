"""Use all 32 for a separate pooled solve. No 16-order cache."""
from .later import START
from .records import read,archive,require,canonical,digest,measure,total
from .review.rival import solve
from .compile import emit


def unit(t):
    x,y=t['x'],t['y']
    require(len(x)==32 and t['sha']==digest(canonical([x,y])),'late tape')
    (s,log),c=measure(solve,x,y)
    z,fee=measure(emit,s)
    v=dict(z,cost=total(c,fee),work=log,prefix=t['sha'])
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms={'rival-cold':v})


if __name__=='__main__':
    ts=read('buy-late',START)
    archive('pooled-late',lambda g,k:unit(ts[g,k]),start=START)
