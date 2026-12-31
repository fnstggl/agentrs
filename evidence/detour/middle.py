"""Allow intermediate service deadlines, retaining the measured endpoint fits."""
from .records import read,archive,measure,total,digest,canonical
from .review.rival import solve
from .compile import emit


def unit(t):
    fits={}
    for n in (20,24):
        x,y=t['x'][:n],t['y'][:n]
        (s,log),c=measure(solve,x,y)
        v,w=measure(emit,s)
        fits[n]=dict(v,work=log,cost=total(c,w),prefix=digest(canonical([x,y])))
    return dict(g=t['g'],k=t['k'],sha=t['sha'],fits=fits)


if __name__=='__main__':
    t=read('buy-rival')
    archive('middle',lambda g,k:unit(t[g,k]))
