"""Public operations. Zero is an ordinary space and cannot attach to another glyph."""
from lab.graph import check

OPEN = [[0]*28,[1]+[0]*27]


def word(w,length=28):
    check(type(w) is list and len(w)==length)
    check(all(type(v) is int and 0<=v<=24 for v in w))


def prices(n):
    check(type(n) is int and 0<=n<=32)
    return dict(resets=n,symbols=28*n,requests=n,replies=28*n,actions=30*n)


def history(x,y,n):
    check(len(x)==len(y)==n and x[:2]==OPEN[:n])
    for w,a in zip(x,y):
        word(w)
        check(type(a) is list and len(a)==28 and all(type(v) is int for v in a))


def relation(a):
    check(type(a) is list and len(a)==24)
    for row in a:
        check(type(row) is list and len(row)==24 and all(type(v) is int and v in (0,1) for v in row))


def model(kind,matrix=None,glyph=None):
    if kind=='line':
        check(matrix is glyph is None)
        return dict(kind=kind)
    if kind=='key':
        check(matrix is None and type(glyph) is int and 1<=glyph<=24)
        return dict(kind=kind,glyph=glyph)
    check(kind in ('suffix','optimal') and glyph is None)
    relation(matrix)
    return dict(kind=kind,matrix=matrix)
