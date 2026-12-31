"""Include the two independent measurement solvers with actual fallback fit cost."""
import sys
from .review import profile_limit,rival
from .fit import package,unit
from .records import read,archive,measure,digest,canonical,require,total


def run(t,base):
    def solve(x,y):
        prefix=digest(canonical([x,y]))
        other=base['arms']['consensus'+('-cold' if len(x)==32 else '')]
        require(prefix==other['prefix'],'fallback')
        output={}
        for name,method in [('center',rival.solve),('bridge',profile_limit.solve)]:
            (s,w),c=measure(method,x,y)
            log=dict(inversion=w,fallback=s is None)
            if s is None:
                output[name]=dict(other,work=dict(log,parent=other['sha']),
                                  cost=total(c,other['cost']))
            else:
                output[name]=package(s,log,c,prefix)
        return output
    return unit(t,solve,None)


if __name__=='__main__':
    for b in sys.argv[1:]:
        tapes,base=[read(v+'-'+b)for v in ('buy','base')]
        archive('challenge-'+b,lambda g,k:run(tapes[g,k],base[g,k]))
