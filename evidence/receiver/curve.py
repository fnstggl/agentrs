"""Diagnose early measurements on the same Seek tapes. No new purchases."""
from pathlib import Path
import sys,resource
import numpy as np
from work.route import digest,canonical,commit_once
from rollup.practice import now,since
from lab.patch_flow import build,check,fit,evaluate,LINEAR
from .screen import KINDS,goals,answers,charges,load
from .retain import weights,graph,draw,costs,Posterior,ROUTE
from .mass import fingerprint

STEPS = ('flat','hundred','thousand','live','shuffled')


def programs(x,y,w):
    p = Posterior()
    for a,v in zip(x,y,strict=True):
        p.append(a,v)
    if p.route or all(not b for _,b in p.data):
        return dict.fromkeys(STEPS,ROUTE if p.route else LINEAR),{}
    batch,distance,bill = draw(3,p.data,2048,19096350)
    chosen = {a:graph(batch[costs(distance,w[a]).argmin()]) for a in STEPS}
    return chosen,dict(stats=bill,samples=fingerprint(batch),features=fingerprint(distance))


def trial(g,k,tape,w):
    queries = goals(g)
    truth = answers(g,k,queries)
    result = {}
    for n in (0,1,2,4,8):
        x,y = tape['x'][:n],tape['y'][:n]
        models,stats = programs(x,y,w)
        rec = dict(charges=charges(x),work=stats,answers={})
        for a,m in models.items():
            raw = build(m).dump()
            sign,errors = fit(raw,x,y) if n else (0,[0,0])
            z = evaluate(raw,sign,queries).tolist()
            hits = sum(u==v for u,v in zip(z,truth,strict=True))
            rec['answers'][a] = dict(model=m,graph=digest(raw.encode()),sign=sign,paid=errors,
                                     answers=digest(canonical(z)),hits=hits)
        result[str(n)] = rec
    return result


def run(root):
    d = root/'curve'
    d.mkdir(exist_ok=True)
    w = weights(root)
    src = load(root/'pool'/'seek'/'key')
    check(src['weights']==w and all(digest(Path(p).read_bytes())==v for p,v in src['files'].items()))
    names = ('receiver/curve.md','receiver/curve.py')
    commit_once(d/'key',canonical(dict(files={p:digest(Path(p).read_bytes()) for p in names},prior=src)))
    for g in range(16):
        for k in KINDS:
            name = f'{g}-{k}.json'
            if (d/name).exists():
                continue
            t = now()
            tape = load(root/'buy'/'seek'/name)[0]['tape']
            data = trial(g,k,tape,w)
            bill = dict(time=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(d/name,canonical([data,bill]))
        print(g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
