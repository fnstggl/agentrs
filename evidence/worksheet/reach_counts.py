"""Finite path counts and ambiguity certificates with no worksheet draws."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import perm
import json
import numpy as np
if __package__:
    from .reach import satisfy, paths, separate
else:
    from reach import satisfy, paths, separate


def patterns(prefix=()):
    # One restricted-growth string per ordered triple of tests up to column names.
    if len(prefix) == 6:
        edges = tuple(zip(prefix[::2], prefix[1::2]))
        if len(set(edges)) == 3 and all(a != b for a,b in edges):
            yield edges, perm(8,max(prefix)+1)
    else:
        for i in range(max(prefix,default=-1)+2):
            yield from patterns(prefix+(i,))


@lru_cache(None)
def grid(n,m,base):
    rows = np.asarray(list(product(*([range(4)]*n + [range(4-base,4)]*m))))
    return rows[:,:n], rows[:,n:]


def occupancy(edges, base):
    # base 0 current, base 3 history after all tested references are set,
    # base 4 history after precisely one uniform row
    left, right = zip(*edges)
    if base == 0:
        x,_ = grid(max((*left,*right))+1,0,0)
        a,b = x[:,left],x[:,right]
    else:
        u,v = sorted(set(left)),sorted(set(right))
        x,z = grid(len(u),len(v),base)
        a = x[:,[u.index(i) for i in left]]
        b = z[:,[v.index(i) for i in right]]
    codes = (a >= b) @ np.array([4,2,1])
    counts = np.bincount(codes, minlength=8)
    return tuple(Fraction(int(n),len(codes)) for n in counts)


def census(base):
    total = perm(56,3)
    hist = Counter()
    live_unseen = Counter()
    missing_mass = Counter()
    orbits = 0
    for edges, weight in patterns():
        orbits += 1
        values = occupancy(edges,base)
        if sum(values) != 1:
            raise AssertionError(edges)
        for i,p in enumerate(values):
            hist[p] += weight
            if base == 0 and i != 7 and p:
                for n in (16,32):
                    chance = (1-float(p))**(8*(n-2))
                    live_unseen[n] += weight*chance/total
                    missing_mass[n] += weight*chance*float(p)/total
    if sum(hist.values()) != 8*total:
        raise AssertionError('missing permutations')
    out = dict(patterns=orbits, paths=8*total, impossible=hist[0],
               min_positive=str(min(x for x in hist if x)),
               expected_dead_leaves=str(Fraction(hist[0],total)),
               histogram={str(k):v for k,v in sorted(hist.items())})
    if not base:
        out['expected_unvisited_live_leaves'] = {k:round(v,10) for k,v in live_unseen.items()}
        out['expected_fresh_mass_unvisited'] = {k:round(v,10) for k,v in missing_mass.items()}
    return out


def certificates():
    leaves = list(range(8))
    pairs = [(0,1),(1,2),(4,5),(2,3),(1,0),(5,6),(6,7)]
    a = ('current', pairs, [0,2,1,3,4,5,6,7])
    b = ('current', pairs, [1,2,0,3,4,5,6,7])
    rare = separate(a,b)
    if rare is None or rare[0][:4] != (0,1,2,3):
        raise AssertionError('sparse branch')
    unreachable = [i for i,(_,e) in enumerate(paths(a)) if satisfy(e) is None]
    if 2 not in unreachable:
        raise AssertionError('dormant swap')
    dead = [(0,1),(1,0),(2,3),(3,4),(4,5),(5,6),(6,7)]
    c = ('current',dead,leaves)
    d = ('current',dead,[1,0,2,3,4,5,6,7])
    if separate(c,d) is not None:
        raise AssertionError('equivalence')
    # Both rightmost leaves are reachable, but on their parent x0=x1.
    tie = [(0,1),(2,3),(1,0),(3,4),(4,5),(5,6),(6,7)]
    e = ('current',tie,[2,3,4,5,6,7,0,1])
    f = ('current',tie,[2,3,4,5,6,7,1,0])
    if any(satisfy(q) is None for _,q in paths(e)) or separate(e,f) is not None:
        raise AssertionError('silent equal outputs')
    return dict(sparse=[a,b], sparse_witness=rare, unreachable=unreachable,
                uniform_miss={n:round((255/256)**(8*(n-2)),10) for n in (16,32)},
                dead=[c,d], silent=[e,f])


def main():
    print(json.dumps(dict(current=census(0), history_second=census(4),
                          history_positive=census(3), examples=certificates()), sort_keys=True))


if __name__ == '__main__':
    main()
