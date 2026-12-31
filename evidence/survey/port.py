"""The observable order and the admissible conventional program descriptions."""
from lab.graph import check

OPEN=[[0]+[4]*12,[300]+[4]*12]
DELTA=((0,1),(1,0),(0,-1),(-1,0),(0,0))


def legal(w,n=12):
    check(type(w) is list and len(w)==n+1 and all(type(i) is int for i in w))
    check(0<=w[0]<576 and (all(0<=v<4 for v in w[1:]) or (n==12 and w in OPEN)))


def history(x,y,n):
    check(type(x) is list and type(y) is list and len(x)==len(y)==n and x[:2]==OPEN[:n])
    for j,(w,a) in enumerate(zip(x,y)):
        legal(w)
        check(j<2 or w[1]!=4)
        check(len(a)==12 and all(type(u) is int and abs(u) in (1,2) for u in a))


def prices(n):
    check(type(n) is int and n>=0)
    return dict(orders=n,resets=n,launches=n,moves=12*n,requests=n,replies=12*n,actions=15*n)


def model(kind,field=None,direction=None):
    if kind=='flat':
        check(field is direction is None)
        return dict(kind=kind)
    if kind=='key':
        check(field is None and type(direction) is int and 0<=direction<4)
        return dict(kind=kind,direction=direction)
    check(kind in ('lag','run','edge','start') and direction is None)
    check(type(field) is list and len(field)==576 and all(type(v) is int and v in (0,1) for v in field))
    return dict(kind=kind,field=field)
