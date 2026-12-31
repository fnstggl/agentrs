"""Nine choices in a reset word, followed by eight sensor outputs."""
from lab.graph import check

OPEN = ((0,)*9,(0,)+(1,)*8)
NATURAL = list(range(25))


def valid(w,size=9):
    check(type(w) is list and len(w)==size and all(type(t) is int and 0<=t<=24 for t in w))


def history(x,y,n):
    check(type(x) is type(y) is list and len(x)==len(y)==n and 0<=n<=32)
    check(x[:2]==list(map(list,OPEN[:n])))
    for w,a in zip(x,y):
        valid(w)
        check(type(a) is list and len(a)==8 and all(type(b) is int and b in (0,1) for b in a))


def prices(n):
    return dict(actions=11*n,tokens=9*n,fields=9*n,resets=n,requests=n,replies=8*n)


def program(appeal,ranks):
    check(type(appeal) is bool and type(ranks) is list and len(ranks) in (1,3))
    for row in ranks:
        check(type(row) is list and all(type(v) is int for v in row))
        check(sorted(row)==NATURAL and row[0]==0)


def invert(y):
    return int(sum(sum(w) for w in y[:2])+1-2*y[1][0]>8)
