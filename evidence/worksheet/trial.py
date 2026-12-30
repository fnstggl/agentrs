"""Separate purchases, early and fresh compilation, and isolated workbook replay."""
import json
from pathlib import Path
import resource
import sys
import time
from lab.column_search import solve
from lab.sheet import check, decode, compile_tree, execute, predict
from work.route import canonical, commit_once, digest
from .host import KINDS, blind, goals, port, systems, render
from .inverse import candidates
import numpy as np


def freeze(rows):
    graphs, record = solve(tuple(rows), candidates)
    record['prefix'] = digest(canonical(rows))
    record['graphs'] = {k: dict(spec=spec, digest=digest(raw.encode()), size=len(raw.encode()))
                        for k, (spec, raw) in graphs.items()}
    return record


def clock():
    return time.process_time(), time.monotonic()


def spent(t):
    return [time.process_time()-t[0], time.monotonic()-t[1]]


def acquire(g, name, buyer):
    ask, rows = port(systems(g)[name])
    locked, costs = {}, {}
    t = clock()
    def request(sheet):
        nonlocal t
        ans = ask(sheet)
        if len(rows) in (16, 32):
            n = str(len(rows))
            costs['buy'+n] = spent(t)
            t = clock()
            locked[n] = freeze(rows)
            costs['fit'+n] = spent(t)
            t = clock()
        return ans
    actions = []
    if buyer == 'active':
        from .reach import stream
        paid, actions = stream(request, candidates)
        check(canonical(paid) == canonical(rows))
    else:
        for sheet in blind(g, buyer):
            actions.append(digest(canonical((rows, sheet))))
            request(sheet)
    costs['finish'] = spent(t)
    costs['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    check(len(rows) == 32)
    return dict(tape=rows, log=actions, locks=locked), costs


def mark(y, values):
    return dict(hits=int((y == values).sum()), sheets=int(np.all(y == values, axis=1).sum()),
                outputs=''.join(map(str, values.reshape(-1))))


def judge(case, g, name):
    start = clock()
    rows = case['tape']
    q = goals(g)
    truth = np.asarray(render(systems(g)[name], q))
    check(render(systems(g)[name], [w for w, _ in rows]) == tuple(tuple(v) for w, v in rows))
    scores = {}
    cache = {}
    for n in (16, 32):
        lock = case['locks'][str(n)]
        check(lock['prefix'] == digest(canonical(rows[:n])))
        for label, record in lock['graphs'].items():
            raw = compile_tree(record['spec']).dump()
            check(digest(raw.encode()) == record['digest'] and len(raw.encode()) == record['size'])
            if raw not in cache:
                got = execute(raw, q)
                check(np.array_equal(got, predict(record['spec'], np.array(q))))
                cache[raw] = got
            for cap in (16, 32):
                if cap >= n:
                    paid, labels, flip = decode(rows[:cap])
                    pred = cache[raw]
                    measured = int((predict(record['spec'], paid) == labels).sum())
                    scores[f'{label}-{n}-{cap}'] = dict(mark(truth, 3-pred if flip else pred),
                                                         measured=measured, body=record['digest'], flip=flip)
    return dict(scores=scores, executions=len(cache), targets=digest(canonical(truth.tolist()))), spent(start)


def run(root, buyer, phase):
    folder = root/phase
    folder.mkdir(exist_ok=True, parents=True)
    files = ['worksheet/'+p for p in ('trial.py', 'host.py', 'inverse.py', 'inverse.cpp',
                                       'plan.md', 'screen.md', 'reach.md')]
    if buyer == 'active':
        files.append('worksheet/reach.py')
    files += ['lab/'+p+'.py' for p in ('sheet', 'column_search', 'graph', 'integer_batch')]
    files.append('bookflow/compile.py')
    sources = {p: digest(Path(p).read_bytes()) for p in files}
    commit_once(folder/(buyer+'.key'), canonical(sources))
    check(buyer in ('uniform', 'balanced', 'active') and phase in ('fit', 'judge'))
    if phase == 'judge':
        check(json.loads((root/'fit'/(buyer+'.key')).read_bytes()) == sources)
    for g in range(16):
        for law in KINDS:
            path = folder/f'{g}-{law}-{buyer}.json'
            if not path.exists():
                if phase == 'fit':
                    item = acquire(g, law, buyer)
                else:
                    case = json.loads((root/'fit'/path.name).read_bytes())[0]
                    item = judge(case, g, law)
                commit_once(path, canonical(item))
        print(buyer, phase, g, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), *sys.argv[2:])
