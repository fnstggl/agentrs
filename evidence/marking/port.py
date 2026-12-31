"""Anonymous actions and display bits."""
from .records import require

OPEN=[[0]*8,[4095]*8]


def line(t):
    require(type(t) is int and 0<=t<4096,'flags')


def word(w,n=8):
    require(type(w) is list and len(w)==n,'order')
    for t in w:
        line(t)


def check(x,y):
    require(len(x)==len(y) and 1<=len(x)<=32 and x[:2]==OPEN[:len(x)],'history')
    for w,r in zip(x,y):
        word(w)
        require(type(r) is list and len(r)==8 and
                all(type(j) is int and j in (0,1) for j in r),'readings')


def price(n):
    require(type(n) is int and 0<=n<=32,'price')
    return dict(orders=n,actions=n*26,fields=n*96,values=n*16,commits=n*8,resets=n,
                requests=n,replies=n*8)
