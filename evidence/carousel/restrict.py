"""Challenge the unconstrained forecast without changing its candidate stream."""
import sys
from . import fit
from .review.extra import solve
from .records import read,digest,canonical,measure,require,archive


def compete(x,y):
    sha=digest(canonical([x,y]))
    (s,z),fee=measure(solve,x,y)
    return dict(restricted=fit.package(s,z,fee,sha),
                conditioned=fit.package(z['conditioned'],z,fee,sha))


def unit(t,original):
    v=fit.unit(t,compete,None)
    for m in ('','-cold'):
        a=original['arms']['posterior'+m]['work']
        b=v['arms']['restricted'+m]['work']
        require(all(b[j]==w for j,w in a.items()),'identical stream')
    return v


if __name__=='__main__':
    for b in sys.argv[1:]:
        t,w=read('buy-'+b),read('base-'+b)
        archive('restrict-'+b,lambda g,k:unit(t[g,k],w[g,k]))
