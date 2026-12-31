"""Public reservation alphabet and serialized hypothesis schema."""
from lab.graph import check

OPEN = [[0]*14,[1]+[0]*13]
ORIGINAL = [[i%10] for i in range(24)]


def request(w,length=14):
    check(type(w) is list and len(w)==length)
    check(all(type(t) is int and 0<=t<=24 for t in w))


def history(x,y,n):
    check(0<=n<=32 and type(x) is type(y) is list and len(x)==len(y)==n and x[:2]==OPEN[:n])
    for w,b in zip(x,y):
        request(w)
        check(type(b) is list and len(b)==14 and all(type(v) is int and v in (0,1) for v in b))


def prices(n):
    return dict(actions=n*16,resets=n,orders=n,tokens=n*14,replies=n*14)


def program(kind,jobs):
    check(kind in ('single','reserve','fill') and type(jobs) is list and len(jobs)==24)
    for row in jobs:
        check(type(row) is list and len(row)==(1 if kind=='single' else 2))
        check(all(type(t) is int and 0<=t<10 for t in row) and row==sorted(set(row)))
    if kind!='single':
        check(len(set(map(tuple,jobs)))==len(jobs))
