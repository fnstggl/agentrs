"""Single D01 program counts teams and evaluates the signed interaction graph."""
from functools import lru_cache
from bookflow.compile import Emitter
from lab.graph import check

DELIM=512


def encode(a,b):
    check(len(a)==len(b) and len(a) in (5,10) and all(type(m) is int and 0<=m<256 for m in a+b))
    return a+[DELIM]+[v+256 for v in b]+[DELIM]


@lru_cache(None)
def signed(mask,s):
    values=[s*int((i&mask)==mask) if mask else i.bit_count() for i in range(256)]
    return values+[-v for v in values]+[0]


def build(program):
    check(len(program)<=6)
    e=Emitter()
    u=e.node('input')
    state=e.cell()
    total=e.add(e.read(state),e.gather(u,signed(0,1)))
    prev=None
    for i,j,d,s in program:
        check(all(type(k) is int for k in [i,j,d,s]))
        check(i!=j and 0<=i<8 and 0<=j<8 and d in (0,1) and s in (-1,1))
        if d:
            if prev is None:
                slot=e.cell(DELIM)
                prev=e.read(slot)
                e.write(slot,u)
            available=e.gather(prev,[int(bool(x&1<<i)) for x in range(512)]+[0])
            value=e.gather(u,signed(1<<j,s))
            delta=e.choose(e.eq(available,e.literal(1)),value,e.literal(0))
        else:
            delta=e.gather(u,signed((1<<i)|(1<<j),s))
        total=e.add(total,delta)
    e.write(state,total)
    # Ten shifts on each side. Each signed shift has magnitude at most 14.
    address=e.node('affine',total,1,280)
    return e.finish(e.gather(address,[int(i>=0) for i in range(-280,281)]))
