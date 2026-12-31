"""Paid design validation. A joint uses two different mount indices."""
from lab.graph import check


def validate(w, limit=6):
    check(type(w) is list and len(w) <= limit)
    for t in w:
        check(type(t) is int and 0 <= t < 88)
        if t >= 8:
            check((t-8)//4 % 4 != (t-8) % 4)


def history(x, y, n=32):
    check(type(x) is list and type(y) is list and len(x)==len(y)==n)
    check(x[:2] == [[], [0, 1]][:n])
    for w, b in zip(x, y):
        validate(w)
        check(type(b) is int and b in (0, 1))


def costs(x):
    t = sum(map(len, x))
    n = len(x)
    return dict(actions=t+2*n, tokens=t, resets=n, requests=n,
                fields=2*t+sum(v >= 8 for w in x for v in w))
