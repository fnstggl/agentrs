"""Generate immutable events from predecessor sets. Judge from delivered events."""
from itertools import permutations,product
from random import Random


def pack(mark,site,clock):
    return 64*(3*mark+site)+16*clock[0]+4*clock[1]+clock[2]


def clock(i):
    return ((i//16)%4,(i//4)%4,i%4)


def site(i):
    return (i//64)%3


def seen(a,b):
    return clock(b)[site(a)]>=clock(a)[site(a)]


def evaluate(mode,word):
    if mode=='arrival':
        return int(word[-1]>=192)
    adds = {a for a in word if a>=192}
    clears = {a for a in word if a<192}
    if mode=='set':
        return int(any(not any(seen(a,b) for b in clears) for a in adds))
    if mode=='clear':
        return int(any(all(seen(b,a) for b in clears) for a in adds))
    raise ValueError(mode)


def orders():
    full = list(permutations(range(3),2))
    for flags in product(range(2),repeat=6):
        edges = {i for i,f in zip(full,flags) if f}
        if all(j!=u or (i,v) in edges for i,j in edges for u,v in edges):
            yield [[int(i==j or (j,i) in edges) for j in range(3)] for i in range(3)]


def simple(n):
    for v in orders():
        for ops in product(range(2),repeat=3):
            keys = [pack(ops[j],j,v[j]) for j in range(3)]
            yield from product(keys,repeat=n)


def stress():
    rng = Random(18096350)
    for _ in range(256):
        plan = rng.sample([0,1,2]*3,9)
        history = [set() for _ in range(3)]
        events,closures = [],[]
        for i,s in enumerate(plan):
            h = history[s].copy()
            for j in range(i):
                if rng.randrange(3)==0:
                    h.update(closures[j])
            h.add(i)
            history[s] = h
            closures.append(h)
            v = [sum(plan[j]==b for j in h) for b in range(3)]
            events.append(pack(rng.randrange(2),s,v))
        yield rng.choices(events,k=16)


def calibration():
    a = pack(1,0,[1,0,0])
    b = pack(0,1,[0,1,0])
    return [[a],[a,b],[b,a]]


def witnesses():
    a = pack(1,0,[1,0,0])
    b = pack(0,1,[1,1,0])
    c = pack(0,2,[0,0,1])
    d = pack(1,2,[0,1,1])
    e = pack(0,1,[0,1,0])
    f = pack(0,0,[1,0,0])
    return {'set':[[b,a],[c,a]],'clear':[[e,d],[f,d]]}
