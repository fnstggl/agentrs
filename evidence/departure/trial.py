"""Conventional identification before any experience-based synthesis."""
import json
import math
from pathlib import Path
from random import Random
import resource
import sys
import time
import numpy as np
from lab.departure import build, INSTALLED, refit, evaluate, check
from work.route import canonical, commit_once, digest
from .host import draw, systems, port, initial, KINDS, simulate, tests
from .instrument import Instrument, _simulate
from .solver import fit

DESIGNS = ('instrument', 'dense', 'pair', 'disagree')


def now():
    return time.process_time(), time.monotonic()


def elapsed(t):
    return [time.process_time()-t[0], time.monotonic()-t[1]]


def queue(g, x, y):
    n = len(x)
    _, stats = fit(x, y)
    best = min(stats['costs'])
    rivals = [(s, w if best == 0 else 1.) for s, c, w in
              zip(stats['survivors'], stats['costs'], stats['represented'], strict=True) if c == best]
    scale = sum(w for _, w in rivals)
    rng = Random(7051610+100*g+n)
    batch = []
    for i in range(32):
        lot = draw(rng, 6)
        hist = {}
        for spec, w in rivals:
            pred = tuple(t*stats['sign'] for t in _simulate(spec, lot))
            hist[pred] = hist.get(pred, 0.)+w/scale
        value = math.fsum(-p*math.log(p) for p in hist.values())
        batch.append(dict(index=i, lot=lot, entropy=value, forecasts=list(hist.items())))
    ranked = sorted(batch, key=lambda b:-b['entropy'])
    selected = ranked[:4 if n <= 12 else 8]
    return [r['lot'] for r in selected], dict(fit=stats, candidates=ranked,
               prefix=digest(canonical([x,y])), take=len(selected))


def freeze(spec):
    vm = build(spec)
    obj = vm.dump().encode()
    tables = sum(len(a[1]) for op, *a in vm.ops if op == 'gather')
    return dict(spec=spec, raw=digest(obj), size=len(obj), nodes=len(vm.ops),
                entries=tables, cells=len(vm.initial))


def acquire(g, kind, design):
    ask = port(systems(g)[kind])
    rng = Random(7041610+g)
    x, y, pending = [], [], []
    inst = Instrument()
    plans, locks, identified, log = {}, {}, {}, []
    costs = {}
    for n in range(32):
        start = now()
        if n < 2:
            lot = initial(n)
        elif design == 'instrument':
            lot = inst.next(x, y)
        elif design == 'disagree' and n >= 8:
            if not pending:
                pending, plans[str(n)] = queue(g, x, y)
            lot = pending.pop(0)
        else:
            lot = draw(rng, 6)
            if design == 'pair' and n < 10:
                for row in lot[::2]:
                    row[0] = 72
        log.append(digest(canonical([x,y,lot,plans.get(str(n))])))
        x.append(lot)
        y.append(ask(lot))
        costs[f'buy{n+1}'] = elapsed(start)
        if design == 'instrument' and 8 <= len(x) <= 14:
            start = now()
            identified[str(len(x))] = inst.fit(x,y)
            costs[f'count{n+1}'] = elapsed(start)
        if len(x) in (16,32):
            start = now()
            body = dict(prefix=digest(canonical([x,y])), graphs=dict(start=freeze(INSTALLED)))
            pooled, body['search'] = fit(x,y)
            body['graphs']['pool'] = freeze(pooled)
            if design == 'instrument':
                target, body['derived'] = inst.fit(x,y)
                body['graphs']['derived'] = freeze(target)
            locks[str(len(x))] = body
            costs[f'lock{n+1}'] = elapsed(start)
    check(not pending)
    return dict(x=x,y=y,commit=log,plans=plans,locks=locks,identified=identified), costs


def mark(pred, truth):
    gap = np.abs(truth-pred)
    return dict(last=int((gap[:,-1]==0).sum()), jobs=int((gap==0).sum()), error=int(gap.sum()),
                answers=pred.tolist())


def judge(g, kind, tape):
    start = now()
    system = systems(g)[kind]
    ask = port(system)
    x, y = tape['x'], tape['y']
    check(len(x) == len(y) == 32 and all(ask(lot) == v for lot, v in zip(x,y,strict=True)))
    query = tests(g)
    truth = np.asarray([simulate(system,lot) for lot in query])
    upper = freeze(system[0])
    memo = {}
    def score(graph, cap):
        spec, h = graph['spec'], graph['raw']
        if h not in memo:
            raw = build(spec).dump()
            check(digest(raw.encode()) == h and len(raw.encode()) == graph['size'])
            memo[h] = raw, evaluate(raw,query)
        raw, preds = memo[h]
        sign, errs = refit(raw,x[:cap],y[:cap])
        return dict(mark(sign*preds, truth), key=h, sign=sign, fit=errs)
    ref = score(upper,16)
    check(ref['error']==0)
    result = dict(reference=ref, sentinel=mark(-truth,truth), locks={})
    miss = False
    for n, body in tape['locks'].items():
        m = int(n)
        check(body['prefix'] == digest(canonical([x[:m],y[:m]])))
        grades = {}
        for a,graph in body['graphs'].items():
            for cap in (16,32):
                if cap >= m:
                    grades[f'{a}-{cap}'] = score(graph,cap)
        result['locks'][n] = grades
        miss |= grades[f'pool-{n}']['error']>0 or not body['search']['complete']
    if miss:
        spec, info = fit(x[:16], y[:16], scale=10)
        heavy = freeze(spec)
        result['frontier'] = dict(graph=heavy, search=info, grade=score(heavy,16))
    return result, dict(grade=elapsed(start),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run(path, *designs):
    sources = ['departure/'+n for n in ('host.py','solver.py','solver.cpp','instrument.py',
                'plan.md','screen.md','trial.py','instrument.md')]
    sources += ['lab/departure.py','lab/graph.py','lab/integer_batch.py','bookflow/compile.py']
    key = canonical({p:digest(Path(p).read_bytes()) for p in sources})
    for design in designs or DESIGNS:
        check(design in DESIGNS)
        root = path/design
        root.mkdir(exist_ok=True, parents=True)
        commit_once(root/'key',key)
        for g in range(12):
            for kind in KINDS:
                src = root/f'{g}-{kind}.json'
                ref = root/f'{g}-{kind}-grades.json'
                if not src.exists():
                    commit_once(src,canonical(acquire(g,kind,design)))
                if not ref.exists():
                    record = json.loads(src.read_bytes())[0]
                    commit_once(ref,canonical(judge(g,kind,record)))
            print(design,g,flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), *sys.argv[2:])
