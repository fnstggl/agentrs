"""Independently designed adaptive pair search and solver, also on fixed tapes."""
import sys
from .review import rival
from . import fit,search
from .records import canonical,digest,measure,read,archive


def infer(x,y):
    s,w=rival.solve(x,y)
    if s is None:
        s,p=search.solve(x,y)
        w.update(general=p,medoid=p['minimum'])
    return s,w


def compete(x,y):
    prefix=digest(canonical([x,y]))
    (s,w),c=measure(infer,x,y)
    return dict(project=fit.package(s,w,c,prefix),medoid=fit.package(w['medoid'],w,c,prefix))


if __name__=='__main__':
    for b in sys.argv[1:]:
        t=read('buy-'+b)
        archive('challenge-'+b,lambda g,k:fit.unit(t[g,k],compete,None))
