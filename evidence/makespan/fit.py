"""Meter and store D01 programs separately from the grader."""
import sys
from .collect import read,archive,measure,CACHE
from lab.makespan import build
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
        k,v,bit,work = fit(x,y)
        choices = dict(challenge=(k,v,bit,None))
    else:
        raise ValueError('arm')
    out = {}
    for name,(k,v,bit,loss) in choices.items():
        p = build(k,v,bit)
        data = save(p.dump())
        out[name] = dict(kind=k,v=v,bit=bit,loss=loss,ops=len(p.ops),cells=len(p.initial),**data)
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
