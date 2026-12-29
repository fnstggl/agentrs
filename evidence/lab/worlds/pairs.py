"""Equal-prior twin families for evaluator-only identification bounds."""
from dataclasses import replace
from random import Random
from .bench import World,commission,pairs,direct


def binding(rng,hidden=True):
    return tuple(rng.sample(range(6),6)) if hidden else tuple(range(6))


def motion(wires):
    return tuple(sum(((b>>j)&1)<<w for j,w in enumerate(wires)) for b in range(64))


def details(seed,hidden=True):
    rng=Random(seed)
    order=binding(rng)
    rows=rng.sample(commission(order),8)
    goal=rng.randrange(3)
    orient=[rng.randrange(2) for _ in range(3)]
    laws=tuple(direct(p[rng.randrange(2)],o) for p,o in zip(pairs(order),orient))
    return World(laws,tuple(rows),motion(binding(rng,hidden)),goal,rng.randrange(2),
                 base=rows[0]),pairs(order),orient


def twins(seed,locked=False,hidden=True):
    a,groups,orient=details(seed,hidden)
    i=a.goal
    u,v=groups[i]
    if locked:
        # Buttons for these two controls move both together.
        mask=(1<<u)|(1<<v)
        a=replace(a,movement=tuple((x&~mask)|(mask if (x&mask).bit_count()==1 else 0)
                                   for x in a.movement))
    return tuple(replace(a,laws=a.laws[:i]+(direct(w,orient[i]),)+a.laws[i+1:])
                 for w in (u,v))


def unknown(seed):
    """All 720 unknown bindings crossed with both target laws."""
    from itertools import permutations
    ws=twins(seed,hidden=False)
    for perm in permutations(range(6)):
        move=motion(perm)
        for w in ws:
            yield replace(w,movement=move)


def distance(a,b):
    # Commuting latch flips. A reset or pressing the same button twice cannot
    # shorten a separator. Include one paid sample in the distance.
    assert a.movement==b.movement and a.base==b.base
    return min((m.bit_count()+1 for m in range(64)
                if a.lamps(a.position(m))!=b.lamps(b.position(m))),default=None)
