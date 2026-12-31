"""The only inputs to each method are paid masks and displayed tallies."""
import sys
from .compile import emit
from .records import measure,total,archive,read,digest,canonical,require
from . import port,search

BASE=('old','one','library','random','climb')


def package(s,log,c,prefix):
    v,w=measure(emit,s)
    return dict(v,work=log,cost=total(c,w),prefix=prefix)


def flow(x,y):
    from .review.flow import solve
    s,work=solve(x,y)
    if s is None:
        s,work['fallback']=search.solve(search.table(x,y),'climb')
    return s,work


def fit(x,y,stage):
    port.check(x,y)
    prefix=digest(canonical([x,y]))
    out={}
    if stage=='base':
        (s,log),c=measure(search.initial)
        out['old']=package(s,log,c,prefix)
        data,price=measure(search.table,x,y)
        for m in BASE[1:]:
            (s,log),c=measure(search.solve,data,m)
            log['table']=price
            out[m]=package(s,log,total(c,price),prefix)
    else:
        require(stage=='flow','stage')
        (s,log),c=measure(flow,x,y)
        out['flow']=package(s,log,c,prefix)
    return out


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
