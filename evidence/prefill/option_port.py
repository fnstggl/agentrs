"""Fresh small devices for joint intervention rewards."""
from random import Random
from infix.host import require
from .small import size
from .host import device


def investigate(i):
    n = size(i)
    rng = Random(17096350+i)
    while True:
        w = [rng.randrange(n) for _ in range(3*n)]
        if len(set(w))==n:
            break
    r = rng.sample(list(range(n))*3,3*n)
    ask = device([('last','total')[rng.randrange(2)],0,w,r],bool(rng.randrange(2)))

    def port(q):
        require(all(t<7+21*n or 154<=t<154+3*n for t in q))
        return ask(q)
    return port
