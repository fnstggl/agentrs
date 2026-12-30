"""Blind joint editing, a separate rebuild, then scoring frozen VM bytes."""
import json
from pathlib import Path
import resource
import sys
import time
import numpy as np
from lab.anticipate import phases, objective, imaginary, edit
from lab.indicator import assemble, check
from lab.mixture import words, feature_ids
from lab.reassign import select
from work.route import commit_once, digest, canonical
from .plant import answers, systems, goals
from .transfer import model, proposal, key
from .pilot import grade

NAMES = ('live', 'gaussian', 'shuffled')


def prepare(net, rows):
    start = time.process_time()
    frozen = len(rows) == 16
    check(frozen or len(rows) == 32)
    target = proposal(net, rows, words(847121, 256, 8))
    terms, _ = select(rows, target)
    initial = feature_ids(terms)
    data = dict(start=initial, paid=digest(canonical(rows)))
    base = time.process_time()
    later = proposal(net, rows, imaginary()) if frozen else None
    stages = phases(rows, target, later)
    cost = dict(initial=base-start, stages=time.process_time()-base)
    graphs = {}
    for mode in (('current', 'mean', 'full') if frozen else ('fresh',)):
        start = time.process_time()
        selected, log = edit(initial, objective(stages, mode if frozen else 'current'))
        raw = assemble(selected).dump()
        cost[mode] = time.process_time()-start
        data[mode] = dict(terms=selected, edits=log, raw=digest(raw.encode()), size=len(raw.encode()))
        graphs[mode] = (selected, raw)
    return graphs, data, cost


def trial(src, net, group, law, name):
    wall = time.monotonic()
    file = f'{group}-{law}'
    tape = json.loads((src/'obs'/f'{file}-integrated.json').read_bytes())[0]['rows']
    rows = tuple((tuple(w), v) for w, v in tape)
    early, lock, t0 = prepare(net, rows[:16])
    late, rebuild, t1 = prepare(net, rows)
    start = time.process_time()
    # No assessment outcomes, or previous files containing them, accessible via prepare.
    earlier = json.loads((src/'transfer'/f'{file}-{name}.json').read_bytes())[0]
    record = {'16': lock, '32': rebuild}
    target = goals(group)
    system = systems(group)[law]
    truth = np.array([answers(system, w) for w in target])
    check(all(answers(system, w) == v for w, v in rows))
    for n, graphs in ((16, early), (32, late)):
        saved = record[str(n)]
        check(saved['start'] == feature_ids(earlier[str(n)]['terms']))
        for mode, (terms, raw) in graphs.items():
            saved[mode]['score'] = {str(k): grade(terms, raw, rows[:k], target, truth)
                                    for k in (16, 32) if k >= n}
    return record, dict(early=t0, late=t1, assess=time.process_time()-start,
                        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        wall=time.monotonic()-wall)


def run(src, names):
    out = src/'anticipate'
    out.mkdir(exist_ok=True)
    files = ['aggregate/'+p+'.py' for p in ('anticipate', 'pilot', 'transfer', 'plant', 'train')]
    files += ['lab/'+p+'.py' for p in ('anticipate', 'indicator', 'credit_map',
                                        'reassign', 'mixture', 'integer_batch', 'graph')]
    for name in names:
        check(name in NAMES)
        net = model(src, name)
        commit_once(out/(name+'.key'), canonical(dict(net=None if net is None else key(net),
                    files={p: digest(Path(p).read_bytes()) for p in files})))
        for g in range(16):
            for law in systems(g):
                f = out/f'{g}-{law}-{name}.json'
                if not f.exists():
                    commit_once(f, canonical(trial(src, net, g, law, name)))
            print(name, g, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2:] or NAMES)
