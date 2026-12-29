"""A novelty trap visible in the initial commissioning rows."""
from dataclasses import replace
from random import Random
from .bench import direct
from .pairs import details,twins


def variants(seed):
    a,b=twins(seed,hidden=False)
    _,groups,_=details(seed,False)
    rng=Random(seed+21797)
    # Both sides of a non-goal pair drive five lamps each.
    group=groups[(a.goal+1)%3]
    extra=[direct(w,rng.randrange(2)) for w in group for _ in range(5)]
    rng.shuffle(extra)
    return tuple(replace(w,extra=tuple(extra)) for w in (a,b))


def novelty(a):
    def score(j):
        return sum(abs(sum((2*((x>>j)&1)-1)*(2*a.lamps(x,True)[k]-1) for x in a.rows))
                   for k in range(len(a.laws)+len(a.extra)))
    return max(range(6),key=score)
