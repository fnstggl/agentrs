"""Paid paired sources, with an independent stream for the public questions."""
import json
from pathlib import Path
from random import Random
import resource
import sys
from lab.receiver_probe import openings,charges
from lab.graph import check
from rollup.practice import now,since
from work.route import canonical,digest,commit_once
from .review.solver import probe
from .host import device


def practice(i):
    rng = Random(18496350+i)
    def make():
        terms = [(j,rng.randrange(2)) for j in rng.sample(range(8),4)]
        return sorted([v for a in sorted(terms[j:j+2]) for v in a] for j in (0,2))
    a,d,flag = make(),make(),rng.randrange(2)
    order = rng.sample(['latch','recheck'],2)
    return [device([law,a,d],flag) for law in order]


def schedule(i):
    rng = Random(18596350+i)
    def opposite(x):
        return 256+32*x+((x&31)^31)
    seen = set()
    def mixed(first):
        while True:
            x = first if first is not None else rng.randrange(256)
            c = 256+32*x+rng.randrange(32)
            if c not in seen:
                seen.add(c)
                return c
    while True:
        chosen = rng.sample(range(256),14)
        past,future = chosen[:6],chosen[6:]
        support = [opposite(x) for x in past[:4]]
        seen = set(support)
        active = past+support+[mixed(None) for _ in range(4)]
        opposite_forks = [opposite(x) for x in future[:4]]
        if not (set(opposite_forks)&seen):
            break
    seen.update(opposite_forks)
    codes = active+future+opposite_forks+[mixed(x) for x in future[4:]]
    check(len(set(codes))==len(codes)==30)
    return codes


def episode(i):
    codes = schedule(i)
    queries = openings()+[probe(c) for c in codes]
    pairs = practice(i)
    prefix = [[ask(q.copy()) for q in queries[:16]] for ask in pairs]
    commitment = digest(canonical([codes,prefix]))
    tail = [[ask(q.copy()) for q in queries[16:]] for ask in pairs]
    bill = charges(queries+queries)
    return dict(i=i,codes=codes,observed=prefix,commit=commitment,future=tail,bill=bill)


def run(root):
    root.mkdir(parents=True,exist_ok=True)
    files = ['receiver/lessons.py','receiver/host.py','receiver/review/solver.py',
             'lab/receiver_probe.py','receiver/practice.md','receiver/plan.md']
    commit_once(root/'key',canonical({p:digest(Path(p).read_bytes()) for p in files}))
    idx = []
    for j in range(500):
        path = root/f'{j}.json'
        if not path.exists():
            t = now()
            block = [episode(i) for i in range(j*20,j*20+20)]
            commit_once(path,canonical([block,dict(time=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)]))
        else:
            block = json.loads(path.read_bytes())[0]
            check([a['i'] for a in block]==list(range(j*20,j*20+20)))
        idx.append(digest(canonical(block)))
    commit_once(root/'index',canonical(idx))
    print(len(idx),digest(canonical(idx)))


if __name__=='__main__':
    run(Path(sys.argv[1])/'practice')
