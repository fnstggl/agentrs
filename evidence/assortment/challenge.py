"""Use both the compatible medoid and the forecast projection. Re-run the latter exactly."""
import sys
from . import port
from .records import measure,require,canonical,digest,archive,read
from .fit import package
from .review.rival import solve


def fit(x,y,audit):
    port.check(x,y)
    prefix=digest(canonical([x,y]))
    (s,w),c=measure(solve,x,y)
    out={'project':package(s,w,c,prefix),'medoid':package(w['medoid'],w,c,prefix)}
    if audit:
        (v,l),r=measure(solve,x,y)
        require(canonical([s,w])==canonical([v,l]),'exact solver')
        out['identity']=package(v,l,r,prefix)
        require(out['project']['raw']==out['identity']['raw'],'export')
    return out


def unit(t,audit):
    arms={}
    for n,suffix in ((16,''),(32,'-cold')):
        out=fit(t['x'][:n],t['y'][:n],audit)
        arms.update({k+suffix:v for k,v in out.items()})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,audit='project')


if __name__=='__main__':
    for b in sys.argv[1:]:
        tapes=read('buy-'+b)
        archive('challenge-'+b,lambda g,k:unit(tapes[g,k],b=='rival'))
