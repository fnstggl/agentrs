"""Meter prefix service with all learned state, serialization and VM costs charged."""
import json
from pathlib import Path
from random import Random
import resource
import sys
import time
import numpy as np
from lab.indicator import (Program, assemble, fixed, raw_flags, infer, matrix, normalize,
                           refit, check)
from lab.mixture import proxy, words
from work.route import digest, canonical, commit_once
from .plant import systems, answers
from .transfer import model, lock, key
from .sparse import solve

ARMS = ('memo', 'guard', 'fresh', 'gaussian', 'hard', 'incremental', 'raw')


def incremental(raw, rows, state):
    labels, flip = normalize(rows)
    n = state.get('n', 0)
    x = matrix(Program.load(raw), 12, [w for w, _ in rows[n:]])
    a = x.T@x + np.asarray(state.get('a', np.eye(12)))
    b = x.T@labels[n:] + np.asarray(state.get('b', np.full(12, 8/12)))
    w, d = np.linalg.solve(a, np.column_stack((b, np.ones(12)))).T
    weight = w+(8-w.sum())*d/d.sum()
    state.update(a=a.tolist(), b=b.tolist())
    return weight, flip


def reusable(arm, state, rows):
    new = rows[state['n']:]
    head = np.array(state['w']), state['flip']
    old = infer(state['raw'], head, [w for w, _ in new])
    if not np.array_equal(old, [v for _, v in new]):
        return False
    if arm == 'guard' and not Program.load(state['raw']).initial:
        last = {}
        if any(last.setdefault(w[-1], v) != v for w, v in rows):
            return False
    return True


def serve(net, arm, rows, query, kept):
    state = json.loads(kept) if kept else {}
    reuse = False
    search = None
    if arm in ('incremental', 'raw'):
        raw = state['raw'] if state else assemble(raw_flags()).dump()
        k = 12
    elif arm == 'hard':
        (law, terms, _), search = solve(rows)
        raw, k = assemble(fixed(law, terms)).dump(), 8
    else:
        if state and arm in ('guard', 'memo') and reusable(arm, state, rows):
            raw = state['raw']
            reuse = True
        else:
            _, edits, raw, _ = lock(None if arm == 'gaussian' else net, rows)
            search = dict(edits=len(edits))
        k = 16
    w, flip = head = (incremental(raw, rows, state) if arm == 'incremental' else refit(raw, k, rows))
    guess = infer(raw, head, query)
    result = dict(guess=guess.tolist(), digest=digest(raw.encode()), size=len(raw.encode()),
                  reused=reuse, head=w.tolist(), search=search)
    if arm in ('memo', 'guard', 'raw', 'incremental'):
        state.update(raw=raw, w=w.tolist(), n=len(rows), flip=flip)
        saved = canonical(state)
    else:
        saved = b''
    return result, saved


def workload(src, g, law, caps):
    paid = json.loads((src/'obs'/f'{g}-{law}-integrated.json').read_bytes())[0]['rows']
    rows = tuple((tuple(w), v) for w, v in paid)
    schedule = list(ARMS)
    Random(972731+g*64+caps[0]+int(law == 'select')).shuffle(schedule)
    unit = dict(order=schedule, paid=digest(canonical(paid)), decisions={}, queries={})
    for arm in schedule:
        saved = b''
        net = None
        total = 0.
        failed = False
        trace = {}
        for cap in caps:
            if failed:
                trace[str(cap)] = dict(hits=0, missed=True)
                continue
            query = words(971833+100*g+cap, 16, 8)
            start = time.process_time()
            wall = time.monotonic()
            if net is None and arm in ('fresh', 'memo', 'guard'):
                net = model(src, 'live')
            current, saved = serve(net, arm, rows[:cap], query, saved)
            cpu = time.process_time()-start
            total += cpu
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            failed = total > 10 or peak > 2**20 or len(saved) > 2**20
            current.update(cpu=cpu, wall=time.monotonic()-wall, peak_kib=peak, saved=len(saved),
                           missed=failed, prefix=digest(canonical(rows[:cap])))
            trace[str(cap)] = current
        unit['decisions'][arm] = trace
    # All service calls complete before loading a goal label.
    for cap in caps:
        query = words(971833+100*g+cap, 16, 8)
        y = [answers(systems(g)[law], w) for w in query]
        unit['queries'][str(cap)] = y
        for arm in schedule:
            step = unit['decisions'][arm][str(cap)]
            step['hits'] = 0 if step['missed'] else sum(a == b for a, b in zip(step['guess'], y, strict=True))
        base, update = [unit['decisions'][a][str(cap)] for a in ('raw', 'incremental')]
        if not base['missed'] and not update['missed']:
            check(base['guess'] == update['guess'] and base['digest'] == update['digest'])
            np.testing.assert_allclose(base['head'], update['head'], atol=1.e-10, rtol=0.)
    return unit


def run(src, start=0, end=16):
    out = src/'service'
    out.mkdir(exist_ok=True)
    files = ['aggregate/'+n+'.py' for n in ('service', 'sparse', 'transfer', 'plant')]
    files += ['lab/'+n+'.py' for n in ('indicator', 'mixture', 'reassign', 'credit_map')]
    commit_once(out/'lock', canonical(dict(files={p:digest(Path(p).read_bytes()) for p in files},
                                          net=key(model(src, 'live')))))
    proxy()
    for g in range(start, end):
        for kind in ('select', 'store'):
            for caps in ((4, 8, 16, 32), (32,)):
                path = out/f'{g}-{kind}-{len(caps)}.json'
                if not path.exists():
                    commit_once(path, canonical(workload(src, g, kind, caps)))
        print(g, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), *map(int, sys.argv[2:]))
