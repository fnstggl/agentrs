"""Public reset, frame, terminal request and payment rules."""
from itertools import combinations
from lab.graph import check

PAIRS = tuple((1<<i)|(1<<j) for i,j in combinations(range(16),2))
OPEN = ((0,)*8, (65535,0)*4)


def valid(w, size=8):
    check(type(w) is list and len(w)==size)
    check(all(type(v) is int and 0<=v<65536 for v in w))


def history(x, y, n):
    check(type(x) is list and type(y) is list and len(x)==len(y)==n and 0<=n<=32)
    check(x[:2]==list(map(list,OPEN[:n])))
    for w,b in zip(x,y):
        valid(w)
        check(type(b) is list and len(b)==8 and all(type(v) is int and v in (0,1) for v in b))


def prices(n):
    return dict(actions=26*n, tokens=16*n, resets=n, requests=n, clocks=8*n,
                fields=128*n, replies=8*n)
