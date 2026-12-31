"""Separate paired schedules that delay information about the second reference."""
from random import Random
from .host import meter,world
from .records import archive,read,measure,canonical,digest,require
from .interface import OPEN,history,prices


def schedule(j):
    r = Random(382611)
    x = list(map(list,OPEN))
    for i in range(2,32):
        a,b = r.sample(range(1,25),2)
        x.append([a,b]*4+[a] if i<24+j else [a,0,b,0,a,0,b,0,a])
    return x


def full(g,k):
    def acquire():
        x = schedule(g-375500)
        y = list(map(meter(world(g,k),g+100000),x))
        return x,y
    (x,y),cost = measure(acquire)
    history(x,y,32)
    return dict(g=g,k=k,x=x,y=y,cost=cost,sha=digest(canonical([x,y])),
                prices={str(n):prices(n) for n in (16,32)})


def neutral(tape):
    g,k = tape['g'],tape['k']
    def clone():
        x = tape['x'][:16]+[[0]*9 for _ in range(16)]
        y = list(map(meter(world(g,k),g+100000),x))
        return x,y
    (x,y),cost = measure(clone)
    history(x,y,32)
    require(y[:16]==tape['y'][:16],'clone origin')
    return dict(g=g,k=k,x=x,y=y,cost=cost,sha=digest(canonical([x,y])),
                prices={str(n):prices(n) for n in (16,32)})


if __name__=='__main__':
    archive('tapes-delay',full)
    for b in ['delay','rival']:
        data = read('tapes-'+b)
        archive('quiet-'+b,lambda g,k:neutral(data[g,k]))
