"""Paid measurements separated from checks using reference programs."""
from itertools import combinations
from pathlib import Path
from random import Random
import json
import sys
import resource
import numpy as np
from lab.graph import check
from lab.intervals import build,trace
from lab.rollup import predict,orientation
from rollup.trial import draw,now,since
from work.route import canonical,digest,commit_once
from .host import port,opening,goals,labels,reference,KINDS


def measure(ask,lots):
    x,y,keys = [],[],[]
    for t in lots:
        keys.append(digest(canonical([x,y,t])))
        y.append(ask(t))
        x.append(t)
    return dict(x=x,y=y,keys=keys)


def dense(g):
    rng = Random(14296350+g)
    return [opening(0),opening(1)]+[draw(rng) for _ in range(30)]


def blocks(g):
    rng = Random(14396350+g)
    def row():
        return [rng.randrange(-3,4) for _ in range(6)]
    for _ in range(3):
        suffix = [row() for _ in range(7)]
        yield [opening(0),opening(1)]+[[row()]+suffix for _ in range(14)]


def verify(tree,s,record):
    vm = build(tree)
    x,y = record['x'],np.array(record['y'])
    z = predict(vm.dump(),x)
    check(np.array_equal(y,s*z) and np.array_equal(z,trace(tree,x)))
    if type(tree) is list:
        _,_,_,signals = trace(tree,x,True)
        check(np.array_equal(z[:,0],signals[1,:,0]-signals[3,:,0]))
    fit,costs = orientation(z,y)
    return dict(loss=costs,head=fit)


def probes(g,k):
    send = now()
    base = measure(port(g,k),dense(g))
    tests = [measure(port(g,k),x) for x in blocks(g)] if k in KINDS[3:] else []
    cost = dict(measure=since(send))
    t = now()
    tree,s = reference(g,k)
    vm = build(tree)
    record = dict(dense=base,tests=tests,judge=dict(sign=s,program=digest(vm.dump().encode()),
         nodes=len(vm.ops),size=len(vm.dump()),cells=len(vm.initial),base=verify(tree,s,base)))
    for b in tests:
        info = verify(tree,s,b)
        z = np.array(b['y'])
        pairs = dict(final=[],masked=[])
        for i,j in combinations(range(2,16),2):
            check(b['x'][i][1:]==b['x'][j][1:])
            diff = np.flatnonzero(z[i]!=z[j])
            if z[i,-1]!=z[j,-1]:
                pairs['final'].append([i,j])
            if len(diff) and diff[0]>0:
                pairs['masked'].append([i,j,int(diff[0])])
        b.update(check=info,witness={k:[len(a),a[:1]] for k,a in pairs.items()})
    q = goals(g)
    truth = np.array(labels(g,k,q))
    check(np.array_equal(truth,s*predict(vm.dump(),q)))
    check(np.array_equal(truth,s*trace(tree,q)))
    wrong = int((truth+1==truth).sum())
    peak = int(np.abs(truth).max())
    check(peak<=234 and wrong==0)
    record['judge'].update(answers=digest(canonical(truth.tolist())),reverse=int((truth==-truth).sum()),
                           wrong=wrong,maximum=peak)
    cost.update(audit=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return record,cost


def run(root):
    root.mkdir(parents=True,exist_ok=True)
    files = ['intervals/'+s for s in ('plan.md','feasibility.md','feasibility.py','host.py')]
    files += ['lab/intervals.py','lab/capture.py','lab/rollup.py','lab/graph.py',
              'lab/integer_batch.py','capture/host.py','bookflow/compile.py','rollup/trial.py']
    commit_once(root/'key',canonical({p:digest(Path(p).read_bytes()) for p in files}))
    summary = []
    for g in range(16):
        data = {}
        for k in KINDS:
            f = root/f'{g}-{k}.json'
            if not f.exists():
                commit_once(f,canonical(probes(g,k)))
            data[k] = json.loads(f.read_bytes())[0]
        u,v = (data[k]['dense']['y'] for k in KINDS[3:])
        check(u[:2]==v[:2])
        first = min((i+1 for i in range(32) if u[i]!=v[i]),default=None)
        result = dict(g=g,first=first)
        for k in KINDS[3:]:
            result[k] = {q:sum(t['witness'][q][0] for t in data[k]['tests'])
                         for q in ('final','masked')}
        summary.append(result)
    print(canonical(summary).decode())


if __name__=='__main__':
    run(Path(sys.argv[1]))
