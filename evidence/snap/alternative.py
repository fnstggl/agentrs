"""Independently developed inference. Count its full work for each nominee."""
import sys
from . import port,fit
from .review import solver
from .records import measure,digest,canonical,archive,read


def candidates(x,y):
    port.check(x,y)
    prefix=digest(canonical([x,y]))
    (s,w),c=measure(solver.solve,x,y)
    return {m:fit.package(a,w,c,prefix)
            for m,a in (('projection',s),('peak',w['peak']),('medoid',w['medoid']))}


if __name__=='__main__':
    for name in sys.argv[1:]:
        t=read('buy-'+name)
        archive('alt-'+name,lambda g,k:fit.unit(t[g,k],candidates,None))
