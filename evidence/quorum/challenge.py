"""Run the independent conventional search over every identical paid prefix."""
import sys
from .review.rival import solve
from .fit import unit,package
from .records import read,archive,measure,digest,canonical


def invert(x,y):
    (s,log),c=measure(solve,x,y)
    return dict(compatible=package(s,log,c,digest(canonical([x,y]))))


if __name__=='__main__':
    for b in sys.argv[1:]:
        t=read('buy-'+b)
        archive('challenge-'+b,lambda g,k:unit(t[g,k],invert,None))
