"""Public direct and fork probes, including the cost of immutable retries."""
from .graph import check


def change(i,p,m,v):
    check(type(m) is int and 0<=m<32 and 0<=p<i<=6 and v in (0,1))
    return 448*i+64*p+2*m+v


def openings():
    return [[change(1,0,2,1)],[change(1,0,0,1)]]


def direct(p,q):
    return [change(1,0,p,0),change(2,0,q,1)]


def fork(p,q,s):
    a,b = direct(p,q)
    return [a,b,change(3,1,s,0),b]


def charges(x):
    n = sum(map(len,x))
    return dict(resets=len(x),replies=len(x),deliveries=n,ids=n,parents=n,metadata_bits=5*n,
                values=n,retries=sum(len(w)-len(set(w)) for w in x))
