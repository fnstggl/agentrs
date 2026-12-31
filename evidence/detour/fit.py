"""One fitted executable per prefix and method. No access to fresh pages."""
import sys
from .compile import emit
from .records import measure,total,archive,read,digest,canonical,require
from itinerary import port
from . import search

BASE=('old','constant','one','library','random','climb')
CHALLENGE=('rival','identity')


def fit(x,y,stage):
    port.check(x,y)
    if stage=='challenge':
        from .review.rival import solve
        pick=lambda a,b,m:solve(a,b)
        methods=CHALLENGE
    else:
        require(stage=='base','stage')
        pick=search.solve
        methods=BASE
    options={}
    for m in methods:
        (s,log),c=measure(pick,x,y,m)
        v,w=measure(emit,s)
        options[m]=dict(v,work=log,cost=total(c,w),prefix=digest(canonical([x,y])))
    if stage=='challenge':
        a,b=options['rival'],options['identity']
        require(a['raw']==b['raw'] and a['spec']==b['spec'],'identical solver')
    return options


def unit(t,stage):
    require(t['sha']==digest(canonical([t['x'],t['y']])),'tape')
    arms={}
    for n,suffix in ((16,''),(32,'-cold')):
        out=fit(t['x'][:n],t['y'][:n],stage)
        arms.update({k+suffix:v for k,v in out.items()})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


if __name__=='__main__':
    stage=sys.argv[1]
    for b in sys.argv[2:]:
        tapes=read('buy-'+b)
        archive(stage+'-'+b,lambda g,k:unit(tapes[g,k],stage))
