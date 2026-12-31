"""Practice-only stream. No development group or target expression leaves the port."""
from random import Random
from .source import BINARY, UNARY, port


def investigate(i):
    r = Random(9102700+i)
    a,b,c = (r.randrange(6) for _ in range(3))
    op,other = r.choice(BINARY),r.choice(BINARY)
    left = r.randrange(2)
    tree = [op,[other,a,b],c] if left else [op,a,[other,b,c]]
    if r.randrange(2):
        side = 1 if left else 2
        places = ((),(1,),(2,),(side,1),(side,2))
        spot = r.choice(places)
        name = r.choice(UNARY)
        if not spot:
            tree = [name,tree]
        elif len(spot)==1:
            j, = spot
            tree[j] = [name,tree[j]]
        else:
            j,k = spot
            tree[j][k] = [name,tree[j][k]]
    return port((tree,1-2*r.randrange(2)))
