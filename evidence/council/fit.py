"""Build a single cold artifact per prefix and method."""
import sys
from fractions import Fraction
from lab.council import build
from .interface import NATURAL, history, invert
from .records import read, archive, measure, require, canonical, digest


def score(x,y):
    wins,n = [0]*25,[0]*25
    sign = invert(y)
    for w,b in zip(x,y):
        for c,v in zip(w[1:],b):
            n[c] += 1
            wins[c] += v^sign
    order = sorted(range(1,25),key=lambda c:Fraction(wins[c]+1,n[c]+2))
    ranks = [0]+[1+order.index(i) for i in range(1,25)]
    return (False,[ranks]),dict(flip=sign,wins=wins,plays=n)


def emit(fn):
    def go():
        (appeal,ranks),info = fn()
        return dict(appeal=appeal,ranks=ranks,work=info,raw=build(appeal,ranks).dump())
    row,cost = measure(go)
    return dict(row,cost=cost)


def base(tape):
    from .host import world
    a = {'start':emit(lambda:((False,[NATURAL]),{})),
         'oracle':emit(lambda:(world(tape['g'],tape['k'])[:2],dict(privileged=True)))}
    for n,tag in [(16,''),(32,'-cold')]:
        a['score'+tag] = emit(lambda:score(tape['x'][:n],tape['y'][:n]))
    return a


def fit(tape,fn):
    x,y = tape['x'],tape['y']
    history(x,y,32)
    require(digest(canonical([x,y]))==tape['sha'],'tape')
    return dict(g=tape['g'],k=tape['k'],sha=tape['sha'],arms=fn(tape))


if __name__=='__main__':
    stage,buyer = sys.argv[1:3]
    tapes = read('tapes-'+buyer)
    if stage=='base':
        fn = base
    elif stage=='fit':
        from .pooled import pooled as fn
    else:
        raise ValueError(stage)
    archive(stage+'-'+buyer,lambda g,k:fit(tapes[g,k],fn))
