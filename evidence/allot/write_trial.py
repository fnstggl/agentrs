"""Separate emission and grading. Charge all diagnostic solver variants together."""
import sys
from .collect import read,measure,archive,CACHE
from work.route import canonical,digest,commit_once,require


def export(x,y):
    from .writer import make,compile_model
    folder = CACHE/'graphs'
    folder.mkdir(parents=True,exist_ok=True)
    models,bill = make(x,y)
    for m in models.values():
        program = compile_model(m)
        raw = program.dump().encode()
        m.update(sha=digest(raw),bytes=len(raw),ops=len(program.ops),cells=len(program.initial))
        commit_once(folder/m['sha'],raw)
    require(models['restore']==models['live'],'failed restoration')
    require(models['cut']['ops']==models['sham']['ops'],'unmatched intervention')
    return dict(models=models,bill=bill)


def fit(buyer,stop=0):
    tapes = read('tapes',buyer)
    def unit(g,k):
        d = tapes[g,k]['data']
        caps = {}
        for n in (16,32):
            x,y = d['x'][:n],d['y'][:n]
            sha = digest(canonical([x,y]))
            out,cost = measure(export,x,y)
            require(sha==digest(canonical([x,y])),'input')
            caps[str(n)] = dict(sha=sha,cost=cost,**out)
        return dict(g=g,k=k,caps=caps)
    archive('writer',buyer,unit,stop)


if __name__=='__main__':
    fit(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
