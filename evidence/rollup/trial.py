"""One bounded purchase and deployment path for the log synthesis screen."""
from collections import defaultdict
import json
import math
from pathlib import Path
from random import Random
import resource
import sys
import time
import numpy as np
from lab.rollup import build, predict, orientation, trace, check, validate
from work.route import canonical, digest, commit_once
from .source import KINDS, systems, initial, port, labels, goals
from .short import fixed
from .search import fit

BUYERS = ('dense','paired','active')


def now():
    return time.process_time(), time.monotonic()


def since(t):
    return time.process_time()-t[0],time.monotonic()-t[1]


def draw(rng):
    return [[rng.randrange(-3,4) for _ in range(6)] for _ in range(8)]


def paired(rng):
    a,b = draw(rng),draw(rng)
    return [a]+[[[w[k] if k == j else v[k] for k in range(6)]
                 for v,w in zip(a,b,strict=True)] for j in range(6)]


def verify_search(x,y,info):
    inputs, outputs = np.asarray(x),np.asarray(y)
    for tree,cost,sign in zip(info['survivors'],info['costs'],info['signs'],strict=True):
        validate(tree)
        s,err = orientation(trace(tree,inputs), outputs)
        check(s == sign and min(err)==cost)
    check(info['costs'][0] == min(info['costs']))


def rank(g,n,info):
    rng = Random(8661710+100*g+n)
    candidates = [draw(rng) for _ in range(32)]
    x = np.array(candidates)
    scores = np.array(info['costs'])
    w = np.exp((scores.min()-scores)/8.)
    w /= w.sum()
    forecasts = [s*trace(t,x) for s,t in zip(info['signs'],info['survivors'],strict=True)]
    events = []
    for i in range(32):
        hist = defaultdict(float)
        for z,prob in zip(forecasts,w,strict=True):
            hist[tuple(z[i].tolist())] += float(prob)
        h = math.fsum(-v*math.log(v) for v in hist.values() if v>0)
        events.append(dict(index=i,entropy=h,answers=list(hist.items())))
    order = sorted(events,key=lambda r:-r['entropy'])
    count = 4 if n < 16 else 8
    return [candidates[d['index']] for d in order[:count]],dict(
        options=digest(canonical(candidates)),ranked=order,selected=count,weights=w.tolist())


def freeze(tree):
    vm = build(tree)
    b = vm.dump().encode()
    return dict(tree=tree,sha=digest(b),size=len(b),nodes=len(vm.ops),cells=len(vm.initial),
                tables=sum(len(a[1]) for op,*a in vm.ops if op=='gather'))


def acquire(g,inspect,buyer):
    rng = Random((8561710 if buyer=='paired' else 8461710)+g)
    x,y,commit,pending = [],[],[],[]
    bank,events,locks,bills = {},{},{},{}
    def pooled(n):
        if n not in bank:
            t = now()
            best,info = fit(x,y)
            check(best==info['survivors'][0])
            bills[f'fit{n}'] = since(t)
            verify_search(x,y,info)
            bank[n] = info
        return bank[n]
    for n in range(32):
        if len(x) in (16,32) and len(x) not in bank:
            raise RuntimeError('missing prior lock')
        if buyer == 'active' and n >= 8 and not pending:
            info = pooled(n)
            start = now()
            pending,events[n] = rank(g,n,info)
            bills[f'queue{n}'] = since(start)
        start = now()
        if n < 2:
            lot = initial(n)
        elif buyer == 'paired':
            if not pending:
                pending = paired(rng)
            lot = pending.pop(0)
        elif pending:
            lot = pending.pop(0)
        else:
            lot = draw(rng)
        commit.append(digest(canonical([x,y,lot,events.get(n),bank.get(n)])))
        label = inspect(lot)
        x.append(lot)
        y.append(label)
        bills[f'buy{n+1}'] = since(start)
        if len(x) in (16,32):
            cap = len(x)
            solver = pooled(cap)
            start = now()
            programs,stats = fixed(x,y)
            programs['search'] = solver['survivors'][0]
            locks[cap] = dict(prefix=digest(canonical([x,y])),library=stats,
                              graphs={k:freeze(tree) for k,tree in programs.items()})
            bills[f'fixed{cap}'] = since(start)
    return dict(x=x,y=y,commit=commit,bank=bank,events=events,locks=locks),bills


def mark(pred,y):
    err = np.abs(pred-y)
    return dict(last=int((err[:,-1]==0).sum()),hits=int((err==0).sum()),
                complete=int((err.sum(axis=1)==0).sum()),loss=int(err.sum()),answers=pred.tolist())


def deploy(graph,n,x,y,query,truth):
    tree = graph['tree']
    raw = build(tree).dump()
    check(digest(raw.encode())==graph['sha'] and freeze(tree)==graph)
    forecast = predict(raw,query)
    check(np.array_equal(forecast,trace(tree,np.array(query))))
    results = {}
    for cap in (16,32):
        if cap >= n:
            measured = predict(raw,x[:cap])
            check(np.array_equal(measured,trace(tree,np.array(x[:cap]))))
            sign,cost = orientation(measured,y[:cap])
            results[str(cap)] = dict(mark(sign*forecast,truth),sign=sign,fit=cost,key=graph['sha'])
    return results


def verify(g,k,record):
    system = systems(g)[k]
    x,y = record['x'],record['y']
    check(len(x)==len(y)==32 and labels(system,x)==y)
    for n,lock in record['locks'].items():
        check(lock['prefix']==digest(canonical([x[:int(n)],y[:int(n)]])))
    query = goals(g)
    truth = np.asarray(labels(system,query))
    return x,y,query,truth


def judge(g,k,record):
    start = now()
    x,y,query,truth = verify(g,k,record)
    tree, sign = systems(g)[k]
    raw = build(tree).dump()
    check((sign*predict(raw,x)).tolist()==y)
    check(np.array_equal(sign*predict(raw,query),truth))
    ceiling = deploy(freeze(tree),16,x,y,query,truth)
    result = dict(sentinel=mark(-truth,truth),known=ceiling,truth=digest(canonical(truth.tolist())),
                  scores={})
    for n,lock in record['locks'].items():
        for arm,graph in lock['graphs'].items():
            measurements = deploy(graph,int(n),x,y,query,truth)
            if arm == 'search':
                check(min(measurements[n]['fit'])==record['bank'][n]['costs'][0])
            result['scores'][arm+'-'+n] = measurements
    return result, dict(grade=since(start),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def extended(g,k,tape):
    x,y = tape['x'][:16],tape['y'][:16]
    start = now()
    tree,info = fit(x,y,scale=10)
    graph = freeze(tree)
    charge = dict(fit=since(start))
    start = now()
    verify_search(x,y,info)
    scores = deploy(graph,16,*verify(g,k,tape))
    charge.update(grade=since(start),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return dict(info=info,graph=graph,scores=scores),charge


def run(folder,buyer,lo=0,hi=16):
    check(buyer in (*BUYERS,'extended'))
    path = folder/buyer
    path.mkdir(exist_ok=True,parents=True)
    files = ['rollup/'+n for n in ('source.py','short.py','trial.py','search.py','search.cpp',
                                    'plan.md','screen.md')]
    files += ['lab/rollup.py','lab/graph.py','lab/integer_batch.py','bookflow/compile.py']
    commit_once(path/'key',canonical({p:digest(Path(p).read_bytes()) for p in files}))
    for g in range(lo,hi):
        for k in (KINDS if buyer!='extended' else KINDS[3:]):
            name = f'{g}-{k}.json'
            f = path/name
            if buyer=='extended':
                if not f.exists():
                    tape = json.loads((folder/'active'/name).read_bytes())[0]
                    commit_once(f,canonical(extended(g,k,tape)))
                continue
            if not f.exists():
                commit_once(f,canonical(acquire(g,port(systems(g)[k]),buyer)))
            grade = path/f'{g}-{k}-grade.json'
            if not grade.exists():
                commit_once(grade,canonical(judge(g,k,json.loads(f.read_bytes())[0])))
        print(g,buyer,flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
