"""Retain lossless structural parameters, exact D01 hashes and local canonical bytes."""
import sys
from .collect import CACHE,read,measure,archive
from . import inverse
from lab.allot import build
from work.route import require,commit_once,canonical,digest


def invoke(arm,x,y):
    if arm=='search':
        return inverse.fit(x,y)
    if arm in ('challenge','paired'):
        if arm=='challenge':
            from .challenge import fit
        else:
            from .paired import fit
        (k,v),work = fit(x,y)
        return {arm:[k,v,None]},work
    raise ValueError('solver')


def select(arm,x,y):
    choices,bill = invoke(arm,x,y)
    models = {}
    folder = CACHE/'graphs'
    folder.mkdir(parents=True,exist_ok=True)
    for name,(law,params,loss) in choices.items():
        raw = build(law,params).dump().encode()
        sha = digest(raw)
        commit_once(folder/sha,raw)
        models[name] = dict(kind=law,v=params,loss=loss,sha=sha,bytes=len(raw))
    return dict(models=models,bill=bill)


def run(arm,buyer,stop=0):
    tapes = read('tapes',buyer)
    def unit(g,k):
        d = tapes[g,k]['data']
        caps = {}
        for n in (16,32):
            x,y = d['x'][:n],d['y'][:n]
            sha = digest(canonical([x,y]))
            out,cost = measure(select,arm,x,y)
            require(sha==digest(canonical([x,y])),'inference mutated input')
            caps[str(n)] = dict(sha=sha,cost=cost,**out)
        return dict(g=g,k=k,caps=caps)
    archive(arm,buyer,unit,stop)


if __name__=='__main__':
    run(*sys.argv[1:3],int(sys.argv[3]) if len(sys.argv)>3 else 0)
