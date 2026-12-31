"""Meter and store D01 programs separately from the grader."""
import sys
from .collect import read,archive,measure,CACHE
from lab.bitcost import build
from work.route import require,digest,canonical,commit_once


def save(raw):
    target = CACHE/'programs'
    target.mkdir(exist_ok=True,parents=True)
    sha = digest(raw.encode())
    commit_once(target/sha,raw.encode())
    return dict(sha=sha,bytes=len(raw))


def export(arm,x,y):
    if arm=='search':
        from .search import fit
        choices,work = fit(x,y)
    elif arm=='challenge':
        from .challenge import fit
        k,v,level,work = fit(x,y)
        choices = dict(challenge=(k,v,level,None))
    else:
        raise ValueError('arm')
    out = {}
    for name,(k,v,level,loss) in choices.items():
        require(sorted(v)==[j//6 for j in range(36)],"balance")
        p = build(k,v,level)
        data = save(p.dump())
        out[name] = dict(kind=k,v=v,level=level,loss=loss,ops=len(p.ops),cells=len(p.initial),**data)
    return dict(models=out,bill=work)


def run(arm,buyer,stop=0):
    tapes = read('tapes',buyer)
    def unit(g,k):
        caps = {}
        for n in (16,32):
            d = tapes[g,k]['data']
            x,y = d['x'][:n],d['y'][:n]
            sha = digest(canonical([x,y]))
            output,cost = measure(export,arm,x,y)
            require(digest(canonical([x,y]))==sha,'mutated data')
            caps[str(n)] = dict(sha=sha,cost=cost,**output)
        return dict(g=g,k=k,caps=caps)
    archive(arm,buyer,unit,stop)


if __name__=='__main__':
    run(*sys.argv[1:3],int(sys.argv[3]) if len(sys.argv)>3 else 0)
