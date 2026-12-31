"""Score the registered 24-lot intermediate point, leaving the main scorer locked."""
from pathlib import Path
import resource
import sys
import numpy as np
from lab.capture import build,trace
from lab.rollup import orientation,predict,check
from rollup.trial import now,since,mark
from work.route import canonical,digest,commit_once
from .control import deploy,freeze
from .benchmark import fingerprint,load
from .host import goals,labels,KINDS
from .timing import METHODS


def intermediate(graph,x,y,query,truth):
    check(len(x)==len(y) and len(x)==24)
    tree = graph['tree']
    raw = build(tree).dump()
    check(freeze(tree)==graph and digest(raw.encode())==graph['sha'])
    paid = predict(raw,x)
    check(np.array_equal(paid,trace(tree,x)))
    sign,cost = orientation(paid,y)
    z = predict(raw,query)
    check(np.array_equal(z,trace(tree,query)))
    return dict(mark(sign*z,truth),sha=graph['sha'],sign=sign,errors=cost)


def judge(g,k,cases,root):
    t = now()
    q = goals(g)
    truth = np.asarray(labels(g,k,q))
    results,costs = {},dict(host=since(t))
    for method in METHODS:
        book = cases[method]
        x,y = book['x'],book['y']
        check(labels(g,k,x)==y)
        scored = {}
        for n,lock in book['locks'].items():
            m = int(n)
            check(lock['prefix']==digest(canonical([x[:m],y[:m]])))
            for cap in (16,24,32):
                if cap<m:
                    continue
                key = f'{n}-{cap}'
                t = now()
                execute = intermediate if cap==24 else deploy
                r = execute(lock['graph'],x[:cap],y[:cap],q,truth)
                costs[method+'/'+key] = since(t)
                if method=='original' and 24 not in (m,cap):
                    prior = load(root/'support'/str(cap)/'paired'/f'{g}-{k}.json')[0]
                    check(prior['scores'][n]==r)
                r.update(answers=digest(canonical(r['answers'])))
                scored[key] = r
        results[method] = scored
    return dict(arms=results,truth=digest(canonical(truth.tolist())),lock=digest(canonical(cases))),costs


def run(root):
    folder = root/'timing'
    files = fingerprint()
    for f in ('capture/timing.md','capture/timing.py','capture/support.py'):
        files[f] = digest(Path(f).read_bytes())
    check(load(folder/'key')==files)
    f = 'capture/timing_grade.py'
    commit_once(folder/'grade-key',canonical({**files,f:digest(Path(f).read_bytes())}))
    for g in range(16):
        for k in KINDS:
            dest = folder/f'{g}-{k}-grade.json'
            if not dest.exists():
                data = load(folder/f'{g}-{k}.json')[0]
                check(data['plan']==digest(canonical(load(folder/f'{g}-{k}-plan.json')[0])))
                out,bill = judge(g,k,data['cases'],root)
                bill['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                commit_once(dest,canonical([out,bill]))
        print(g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
