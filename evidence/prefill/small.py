"""Training ports deliver public replies on separate, smaller forms."""
from random import Random
from infix.host import require
from .host import device


def size(i):
    require(type(i) is int and 0<=i<10000)
    return 3+(i//20)%3


def investigate(i):
    n = size(i)
    rng = Random(16796350+i)
    while True:
        w = [rng.randrange(n) for _ in range(3*n)]
        if len(set(w))==n:
            break
    r = rng.sample(list(range(n))*3,3*n)
    mode = ('last','total')[rng.randrange(2)]
    ask = device([mode,0,w,r],bool(rng.randrange(2)))

    def port(q):
        require(all(t<7+21*n or 154<=t<154+3*n for t in q))
        return ask(q)
    return port
