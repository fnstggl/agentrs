"""Separate elapsed-time cells and an integer accumulator in D01."""
from bookflow.compile import Emitter
from . import port
from .records import digest


def emit(s):
    port.valid(s)
    m,b,g=s
    e=Emitter()
    total=e.cell()
    x=e.node('input')
    zero,one=e.literal(0),e.literal(1)
    if m==0:
        cost=one
    elif m==1:
        route=e.gather(x,[i//4 for i in range(96)])
        cost=e.choose(e.eq(route,e.literal(b)),zero,one)
    else:
        assignments=port.assignment(g)
        group=e.gather(x,[assignments[i//4]for i in range(96)])
        delay=e.gather(x,[1+i%4 for i in range(96)])
        cost=zero
        for j in range(4):
            clock=e.cell(3)
            age=e.add(e.read(clock),delay)
            due=e.gather(age,[0,0,0,0,1,1,1,1])
            aged=e.gather(age,[0,1,2,3,3,3,3,3])
            current=e.eq(group,e.literal(j))
            cost=e.choose(current,due,cost)
            selected=zero if m==3 else e.choose(e.eq(due,one),zero,aged)
            e.write(clock,e.choose(current,selected,aged))
    output=e.add(e.read(total),cost)
    e.write(total,output)
    z=e.finish(output)
    raw=z.dump()
    return dict(s=s,raw=raw,sha=digest(raw.encode()),bytes=len(raw),cells=len(z.initial),
                nodes=len(z.ops),charge=len(z.ops)+sum(len(o[2])for o in z.ops if o[0]=='gather'))
