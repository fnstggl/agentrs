"""Single public action, canonical packing and structural checks for the averaging pilot."""
from lab.graph import check

OPEN = [[[0]*27 for _ in range(4)], [[i]*27 for i in (1,2,3,4)]]


def request(u, count=4):
    check(type(u) is list and len(u)==count)
    for frame in u:
        check(type(frame) is list and len(frame)==27)
        check(all(type(x) is int and 0<=x<8 for x in frame))


def pack_word(u):
    request(u,len(u))
    return [512*j+v[3*j]+8*v[3*j+1]+64*v[3*j+2] for v in u for j in range(9)]


def unpack(seq, count=4):
    check(type(seq) is list and len(seq)==9*count)
    check(all(type(v) is int and v//512==j%9 for j,v in enumerate(seq)))
    return [[(q >> b)&7 for q in seq[j:j+9] for b in (0,3,6)] for j in range(0,len(seq),9)]


def model(kind,order=None,tap=None):
    check(kind in ('flat','tap','drop','carry'))
    if kind in ('drop','carry'):
        check(tap is None and type(order) is list and all(type(v) is int for v in order)
              and sorted(order)==list(range(27)))
        return dict(kind=kind,order=order)
    check(order is None)
    if kind=='tap':
        check(type(tap) is int and 1<=tap<27)
        return dict(kind=kind,tap=tap)
    check(tap is None)
    return dict(kind=kind)


def prices(n):
    check(type(n) is int and 0<=n<=32)
    return dict(actions=38*n,resets=n,submitted=36*n,settings=108*n,requests=n,replies=4*n)


def history(x,y,n):
    check(len(x)==len(y)==n and 0<=n<=32 and x[:2]==OPEN[:n])
    for u,v in zip(x,y):
        request(u)
        check(type(v) is list and len(v)==4 and all(type(i) is int and 0<=i<8 for i in v))
