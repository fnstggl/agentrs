"""Local recording source and held goals. No graph or solver."""
from random import Random
from .interface import PAIRS, valid

CASES = ('Plain','Reverse','Rewire','Adjacent','Posted')


def world(g, k):
    if k not in CASES:
        raise ValueError(k)
    r = Random(g)
    edges = sorted(r.sample(PAIRS,16))
    single = r.choice(PAIRS[1:])
    f,m = r.choice((2,5,10)), r.choice((2,5,10))
    flip = r.getrandbits(1)
    if k in CASES[:2]:
        edges = [3]
        flip = int(k=='Reverse')
    if k=='Rewire':
        edges = [single]
    return k=='Posted', edges, f, m, flip


def events(posted, edges, w):
    last = 0
    out = []
    for v in w:
        changed = last^v
        hit = any((changed&e)==e for e in edges)
        out.append(int(hit))
        if hit or not posted:
            last = v
    return out


def rates(env, w):
    posted,edges,f,m,flip = env
    return [100-v if flip else v for z in events(posted,edges,w)
            for v in [100-m if z else f]]


def meter(env, seed, limit=32):
    r = Random(seed)
    n = 0

    def ask(w):
        nonlocal n
        valid(w)
        if n>=limit:
            raise ValueError('purchase limit')
        n += 1
        return [int(r.random()<p/100) for p in rates(env,w)]
    return ask


def goals(g):
    r = Random(g+200000)
    x = []
    for i in range(128):
        prev = 0
        w = []
        for _ in range(24):
            mask = sum(1<<j for j in r.sample(range(16),r.randint(2,5)))
            prev = mask^prev if i<64 else mask
            w.append(prev)
        x.append(w)
    return x
