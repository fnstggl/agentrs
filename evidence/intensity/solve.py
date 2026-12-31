"""Fit with prefix-only access. Release one serialized program for each entry."""
import sys
import numpy as np
from . import inverse,port
from .records import digest,canonical,read,archive,require,eligible,measure,total
from .compile import emit


def release(sp,cost):
    v,b=measure(emit,sp)
    return dict(v,fit=cost,compile=b,cost=total(cost,b))


def fit(x,y):
    a,ca=measure(inverse.conventional,x,y,inverse.FAMILY,6)
    p,cp=measure(inverse.conventional,x,y,inverse.ALL,3)
    out={key:release(a[key],ca) for key in ('best','flat','raw','unguarded')}
    out['pool']=release(p['best'],cp)
    out['start']=release(*measure(lambda:port.BASE))
    return out,dict(family=a,broad=p)


def rival(x,y):
    from .rival import solve_both
    z,fee=measure(solve_both,x,y)
    return {m:release(z[m],fee) for m in ('peak','distilled')},dict(work=z['work'])


def unit(t,fn,limits=(16,32)):
    arms,logs={},{}
    for n in limits:
        x,y=t['x'][:n],t['y'][:n]
        (out,log),bill=measure(fn,x,y)
        for m,z in out.items():
            arms[m+('-cold' if n==32 else '')]=z
        logs[n]=dict(log,all=bill,prefix=digest(canonical([x,y])))
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,logs=logs)


def run(method,name,stop=0):
    t=read('buy-'+name)
    fn={'fit':fit,'rival':rival}[method]
    archive(method+'-'+name,lambda g,k:unit(t[g,k],fn),stop=stop)


if __name__=='__main__':
    for name in sys.argv[2:]:
        run(sys.argv[1],name)
