"""Paid practice only. Never export combination labels or reference assignments."""
import json
import resource
import sys
from pathlib import Path
from work.route import canonical, commit_once, digest
from .source import port, systems
from .trial import now, since
from .baselines import Problem
from lab.graph import check


def example(i):
    group = 500000+i
    kind = ('invert' if i//4 % 2 else 'keep', 'direct', 'range', 'peak')[i % 4]
    spec = systems(group)[kind]
    x, ask, tape = port(spec, group)
    for j in range(16):
        ask(j)
    task = Problem(x)
    law = max(task.base, key=task.base.get)
    pivot, _, attempts = task.mixture(tape, law)
    fresh, test, extra = port(spec, group+200000)
    for j in range(32):
        test(j)
    check(len(tape) == 16 and len(extra) == 32)
    return dict(x=x, paid=tape, pivot=pivot, work=sum(map(len, attempts)), trace=digest(canonical(attempts)),
                future=fresh[2:32], labels=[v ^ extra[1][1] for _, v in extra[2:]],
                verify=digest(canonical([fresh, extra])))


def generate(folder, start, end):
    folder.mkdir(exist_ok=True, parents=True)
    files = ['reconcile/'+n for n in ('source.py', 'practice.py', 'baselines.py', 'assign.py',
                                       'assign.cpp', 'intervention.md')]+['lab/linkage.py']
    commit_once(folder/'key', canonical({p: digest(Path(p).read_bytes()) for p in files}))
    for block in range(start, end):
        p = folder/f'{block}.json'
        if not p.exists():
            t = now()
            batch = [example(block*20+i) for i in range(20)]
            commit_once(p, canonical([batch, dict(time=since(t),
                         peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)]))
        print(block, digest(p.read_bytes()), flush=True)


def index(folder):
    entries = [digest(canonical(json.loads((folder/f'{j}.json').read_bytes())[0])) for j in range(500)]
    commit_once(folder/'index', canonical(entries))
    print(digest(canonical(entries)))


if __name__ == '__main__':
    path = Path(sys.argv[1])
    if len(sys.argv) == 2:
        index(path)
    else:
        generate(path, *map(int, sys.argv[2:]))
