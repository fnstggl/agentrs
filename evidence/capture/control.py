"""Public evidence collection, choice and deployment. No reference models."""
from collections import defaultdict
import math
from random import Random
import numpy as np
from lab.graph import check
from lab.capture import build,trace
from lab.rollup import orientation,predict
from rollup.trial import now,since,draw,paired,mark
from work.route import canonical,digest
from .fixed import fit as fixed

DESIGNS = ('dense','paired','active','axis')


def freeze(tree):
    vm = build(tree)
    raw = vm.dump().encode()
    return dict(tree=tree,sha=digest(raw),size=len(raw),nodes=len(vm.ops),cells=len(vm.initial),
                tables=sum(len(a[1]) for op,*a in vm.ops if op=='gather'))


def inspect(x,y,bank):
    check(len(x)==len(y))
    check(0<len(bank['survivors'])<=16)
    for t,sign,cost in zip(bank['survivors'],bank['signs'],bank['costs'],strict=True):
        p = trace(t,x)
        s,r = orientation(p,y)
        check(s==sign and min(r)==cost)
    return bank['survivors'][0]


def rank(n,candidates,info):
    check(n in (8,12,16,24) and len(candidates)==32)
    supply = info['survivors']
    weights = np.asarray(info.get('weights',[]),dtype=float)
    fallback = not (weights.shape==(len(supply),) and np.isfinite(weights).all()
                    and min(weights)>=0 and weights.sum()>0)
    if fallback:
        costs = np.asarray(info['costs'])
        weights = (costs==costs.min()).astype(float)
    weights /= weights.sum()
    outputs = [s*trace(t,candidates) for t,s in zip(supply,info['signs'],strict=True)]
    forecasts = []
    for j in range(len(candidates)):
        hist = defaultdict(float)
        for w,out in zip(weights,outputs,strict=True):
            hist[tuple(out[j].tolist())] += float(w)
        h = math.fsum(-w*math.log(w) for w in hist.values() if w>0)
        forecasts.append(dict(i=j,answers=list(hist.items()),entropy=h))
    order = sorted(forecasts,key=lambda r:-r['entropy'])
    selected = [f['i'] for f in order[:(4 if n<16 else 8)]]
    return [candidates[j] for j in selected],dict(options=digest(canonical(candidates)),
           ordered=order,selected=selected,weights=weights.tolist(),fallback=fallback)


def acquire(ask,design,rng,pools,solver):
    check(design in DESIGNS)
    x,y,history = [],[],[]
    banks,locks,events,cost = {},{},{},{}
    pending = []

    def rebuild(n):
        if n not in banks:
            q = now()
            best,bank = solver(x,y)
            cost[f'search{n}'] = since(q)
            q = now()
            check(inspect(x,y,bank)==best)
            cost[f'audit{n}'] = since(q)
            banks[n] = bank
        return banks[n]

    for i in range(32):
        if design=='active' and i>=8 and not pending:
            current = rebuild(i)
            start = now()
            pending,events[i] = rank(i,[draw(pools[i]) for _ in range(32)],current)
            cost[f'rank{i}'] = since(start)
        start = now()
        if i<2:
            lot = [[0]*6 for _ in range(7)]+[[3*i]*6]
        elif design=='paired':
            if not pending:
                pending = paired(rng)
            lot = pending.pop(0)
        elif pending:
            lot = pending.pop(0)
        else:
            lot = draw(rng)
            if design=='axis' and i<14:
                lot[0] = [0]*6
                lot[0][(i-2)//2] = 1-2*(i%2)
        history.append(digest(canonical([x,y,lot,banks.get(i),events.get(i)])))
        answer = ask(lot)
        x.append(lot)
        y.append(answer)
        cost[f'lot{i+1}'] = since(start)
        n = i+1
        if n in (16,32):
            bank = rebuild(n)
            start = now()
            models,stats = fixed(x,y)
            models['search'] = bank['survivors'][0]
            cost[f'library{n}'] = since(start)
            start = now()
            locks[n] = dict(prefix=digest(canonical([x,y])),fixed=stats,
                            graphs={k:freeze(t) for k,t in models.items()})
            cost[f'freeze{n}'] = since(start)
    return dict(x=x,y=y,commit=history,bank=banks,events=events,locks=locks),cost


def streams(g,design):
    r = Random((12974310 if design=='paired' else 12874310)+g)
    return r,{n:Random(13074310+100*g+n) for n in (8,12,16,24)}


def deploy(graph,x,y,query,truth):
    check(len(x)==len(y) and len(x) in (16,32))
    tree = graph['tree']
    raw = build(tree).dump()
    check(freeze(tree)==graph and digest(raw.encode())==graph['sha'])
    paid = predict(raw,x)
    check(np.array_equal(paid,trace(tree,x)))
    sign,cost = orientation(paid,y)
    z = predict(raw,query)
    check(np.array_equal(z,trace(tree,query)))
    return dict(mark(sign*z,truth),sha=graph['sha'],sign=sign,errors=cost)
