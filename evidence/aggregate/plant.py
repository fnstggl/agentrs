"""Local instrument and held scoring stream. No candidate generation here."""
from itertools import permutations
from random import Random


OPEN=((0,)*4,(4095,)*4)
WIRES=tuple(permutations(range(12),3))
DEFAULT=tuple((i,(i+1)%12,(i+2)%12) for i in range(8))


def systems(group):
    r=Random(807121+group)
    terms=tuple(r.sample(WIRES,8))
    sign=r.randrange(2)
    return dict(keep=('plain',DEFAULT,0),invert=('plain',DEFAULT,1),
                plain=('plain',terms,sign),store=('store',terms,sign),select=('select',terms,sign))


def answers(system,w):
    law,wiring,orientation=system
    on={j for j in range(12) if w[-1]>>j&1}
    def report(a,b,c):
        if law=='plain':
            return a in on
        if law=='select':
            return (a if b in on else c) in on
        if law!='store':
            raise ValueError(law)
        if c in on:
            for tick in reversed(w):
                if tick>>b&1:
                    return tick>>a&1
        return 0
    n=sum(report(*link) for link in wiring)
    return 8-n if orientation else n


def environment(system):
    paid=[]
    def submit(w):
        if not (type(w) is tuple and len(w)==4 and all(type(x) is int and 0<=x<4096 for x in w)):
            raise ValueError('expected four twelve-bit loads')
        if len(paid)>=32:
            raise ValueError('trial cap')
        n=answers(system,w)
        paid.append((w,n))
        return n
    return submit,paid


def goals(group):
    r=Random(817121+group)
    return [tuple(r.randrange(4096) for _ in range(8)) for _ in range(256)]
