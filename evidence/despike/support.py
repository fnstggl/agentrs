"""Count the full independent conditional partition scan for every prefix."""
import sys
from . import port,fit
from .review import ability
from .records import measure,digest,canonical,archive,read


def candidates(x,y):
    port.check(x,y)
    prefix=digest(canonical([x,y]))
    for fn in (ability.partitions,ability.cdf,ability.winning):
        fn.cache_clear()
    (s,w),c=measure(ability.solve,x,y)
    return {'scan':fit.package(s,w,c,prefix)}


if __name__=='__main__':
    for name in sys.argv[1:]:
        t=read('buy-'+name)
        archive('support-'+name,lambda g,k:fit.unit(t[g,k],candidates,None))
