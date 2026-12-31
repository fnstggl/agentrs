"""Additional inversions. Charge unsupported cases for the common fallback."""
import sys
from . import port

from .fit import package
from .records import canonical,digest,measure,total,require,read,archive


def unit(t,z,solver,names):
    require((t['g'],t['k'],t['sha'])==(z['g'],z['k'],z['sha']) and
            t['sha']==digest(canonical([t['x'],t['y']])),'tape')
    arms={}
    for n,suffix in ((16,''),(32,'-cold')):
        x,y=t['x'][:n],t['y'][:n]
        port.check(x,y)
        key=digest(canonical([x,y]))
        (s,w),c=measure(solver,x,y)
        for i,m in enumerate(names):
            if s is None:
                v=z['arms']['consensus'+suffix]
                require(v['prefix']==key and w['fallback'],'fallback')
                r=dict(v,cost=total(v['cost'],c),work=w)
            else:
                r=package(s if not i else w[m],w,c,key)
            arms[m+suffix]=r
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,audit=None)


if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='hub':
        from .review.hub import solve
        names=('hub',)
    else:
        require(stage=='beam','stage')
        from .review.rival import solve
        names=('beam','peak','medoid')
    for b in sys.argv[2:]:
        t,z=read('buy-'+b),read('base-'+b)
        archive(stage+'-'+b,lambda g,k:unit(t[g,k],z[g,k],solve,names))
