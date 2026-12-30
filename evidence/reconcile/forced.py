"""Measure paired utility of setting each local intervention on paid practice clones."""
import json
from pathlib import Path
import resource
import sys
import numpy as np
from work.route import canonical, digest, commit_once
from lab.graph import check
from lab.link_value import offers, trials
from .trial import now, since
from .source import systems, port


def more(i):
    g = 500000+i
    kind = ('invert' if i//4 % 2 else 'keep', 'direct', 'range', 'peak')[i % 4]
    spec = systems(g)[kind]
    records, decisions, locks = [], [], []
    for j in range(15):
        x, ask, tape = port(spec, 1000000+15*i+j)
        for h in range(32):
            ask(h)
        records.extend(x[2:32])
        decisions.extend(v ^ tape[1][1] for _, v in tape[2:])
        locks.append(digest(canonical([x, tape])))
    return records, decisions, locks


def one(i, row):
    retained, count = offers(row['pivot'], row['x'], row['paid'])
    result = dict(eligible=count, selected=retained, i=i)
    if retained:
        result['before'] = digest(canonical(retained))
        x, y, keys = more(i)
        inputs = np.asarray(row['future']+x)
        labels = np.asarray(row['labels']+y)
        check(len(inputs) == len(labels) == 480)
        result['paired'] = digest(canonical(keys))
        for move in retained:
            decisions = trials(row['pivot'], move['id'], inputs)
            move['prediction'] = digest(np.packbits(decisions).tobytes())
            move['disagreement'] = (decisions != decisions[0]).sum(axis=1).tolist()
            for name, target in [('net', labels), ('shifted', np.roll(labels, 1))]:
                hits = (decisions == target).sum(axis=1)
                move[name] = (hits-hits[0]).tolist()
    return result


def run(folder, start, end):
    dest = folder/'forced'
    dest.mkdir(exist_ok=True)
    src = folder/'practice'
    index = json.loads((src/'index').read_bytes())
    files = ('reconcile/source.py', 'reconcile/forced.py', 'reconcile/value.md', 'lab/linkage.py',
             'lab/exchange.py', 'lab/link_value.py')
    commit_once(dest/'key', canonical(dict(data=digest(canonical(index)),
                files={p:digest(Path(p).read_bytes()) for p in files})))
    for j in range(start, end):
        t = now()
        file = dest/f'{j}.json'
        if not file.exists():
            examples = json.loads((src/f'{j}.json').read_bytes())[0]
            check(digest(canonical(examples)) == index[j])
            results = [one(j*20+i, row) for i, row in enumerate(examples)]
            cost = dict(elapsed=since(t), peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(file, canonical([results, cost]))
        print(j, digest(file.read_bytes()), flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), *map(int, sys.argv[2:]))
