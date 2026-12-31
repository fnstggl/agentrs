"""Only public actions and answers enter a queue release."""
import sys
from .compile import emit
from .records import read,require,measure,total,digest,canonical,archive
from .port import history
from . import infer

BASE=('old','keys','zero','library','random','ridge','climb')
CHALLENGE=('rival','identity')


def fit(x,y,stage):
    history(x,y)
    if stage=='base':
        methods=BASE
        choose=infer.fit
    elif stage=='challenge':
        from .review.rival import solve
        methods=CHALLENGE
        choose=lambda a,b,m:solve(a,b)
    else:
        raise ValueError('stage')
    options={}
    for m in methods:
        (s,log),w=measure(choose,x,y,m)
        z,c=measure(emit,s)
        options[m]=dict(z,work=log,cost=total(w,c),prefix=digest(canonical([x,y])))
    if stage=='challenge':
        require(all(v==options['identity'][k] for k,v in options['rival'].items() if k!='cost'),
                'solver replay')
    return options


def unit(t,stage):
    require(t['sha']==digest(canonical([t['x'],t['y']])),'tape')
    arms={}
    for n,suffix in ((16,''),(32,'-cold')):
        v=fit(t['x'][:n],t['y'][:n],stage)
        arms.update({m+suffix:z for m,z in v.items()})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


if __name__=='__main__':
    stage=sys.argv[1]
    for name in sys.argv[2:]:
        t=read('buy-'+name)
        archive(stage+'-'+name,lambda g,k:unit(t[g,k],stage))
