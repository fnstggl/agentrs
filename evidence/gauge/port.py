"""Only commitments and binary replies cross this boundary."""
from .records import require

OPEN=[[32]*8,[33]*8]
GAINS=(-4,-2,2,4)
MODES=(('memoryless',0),('current',3),('current',4),('flux',3),('flux',4))


def word(x,n=8):
    require(type(x) is list and len(x)==n and all(type(i) is int and 0<=i<36 for i in x),'word')


def history(x,y,n):
    require(type(x) is list and type(y) is list and len(x)==len(y)==n and x[:2]==OPEN[:n],'orders')
    for w,v in zip(x,y):
        word(w)
        require(type(v) is list and len(v)==8 and all(type(i) is int and i in (0,1) for i in v),'bits')


def price(n):
    require(type(n) is int and 0<=n<=32,'purchases')
    return dict(orders=n,resets=n,tokens=8*n,fields=24*n,replies=8*n,requests=n,actions=10*n)


def spec(mode,gains,r):
    require((mode,r) in MODES and type(r) is int and type(gains) is list and len(gains)==8
            and all(type(i) is int and -4<=i<=4 for i in gains),'spec')
    return dict(mode=mode,gains=gains,r=r)
