"""Standalone fixtures for winner inversion without experiment inputs."""
from itertools import combinations
from random import Random


def score(plan,graph):
    total = sum(a.bit_count() for a in plan)
    for i,j,d,s in graph:
        for t in range(d,len(plan)):
            if plan[t-d] & (1<<i) and plan[t] & (1<<j):
                total += s
    return total


def fixture(seed,delay):
    r = Random(3939803+seed)
    pairs = r.sample(list(combinations(range(8),2)),6)
    signs = r.choices([-1,1],k=6)
    lagged = r.sample(range(6),3)
    reverse = [r.randrange(2) for j in range(6)]
    g = []
    for k,(i,j) in enumerate(pairs):
        d = int(delay and k in lagged)
        if d and reverse[k]:
            i,j = j,i
        g.append([i,j,d,signs[k]])
    rows = []
    for k in range(32):
        a = [r.randrange(256) for _ in range(5)]
        b = [r.randrange(256) for _ in range(5)] if k else a.copy()
        rows.append([a,b,int(score(a,g)>=score(b,g))])
    return g,rows


def checks():
    if __package__:
        from .duo_inverse import bank
    else:
        from duo_inverse import bank
    results = {}
    for h in range(4):
        rng = Random(5934870+h)
        held = [([rng.randrange(256) for _ in range(10)],[rng.randrange(256) for _ in range(10)])
                for _ in range(256)]
        for delay in (0,1):
            target,rows = fixture(h,delay)
            truth = [score(a,target)>=score(b,target) for a,b in held]
            for n in (16,32):
                models,stats = bank(rows[:n],shortcut=False)
                for g in models:
                    if not all((score(a,g)>=score(b,g))==y for a,b,y in rows[:n]):
                        raise ValueError('unfaithful graph')
                def hits(g):
                    return sum((score(a,g)>=score(b,g))==bit for (a,b),bit in zip(held,truth))
                results[f'{h}/{delay}/{n}'] = dict(stats,hits=hits(models[0]),base=hits([]))
    return results


if __name__=='__main__':
    import json
    print(json.dumps(checks(),sort_keys=True,separators=(',',':')))
