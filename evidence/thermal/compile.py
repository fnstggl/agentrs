"""Lower incoming links and independent delayed stores to the existing D01."""
from functools import lru_cache
from lab.graph import check
from bookflow.compile import Emitter


def encode(u):
    check(len(u)==8 and all(type(x) is int and -1<=x<=1 for x in u))
    return sum(3**j*(x+1) for j,x in enumerate(u))


@lru_cache(None)
def heating(j):
    return tuple(((v//3**j)%3-1)*16 for v in range(3**8))


def build(graph,weights):
    check(len(graph)==len(weights)==8)
    check(all(type(w) is int and 1<=w<=4 for w in weights))
    e=Emitter()
    command=e.node('input')
    slots=[e.cell() for i in range(8)]
    x=[e.read(k) for k in slots]
    delayed={}
    result=e.literal(0)
    for i,(p,q,d) in enumerate(graph):
        check(all(type(v) is int for v in (p,q,d)) and 0<=p<8 and 0<=q<8 and d in (0,1))
        supply=x[p]
        if d:
            if p not in delayed:
                j=e.cell()
                delayed[p]=e.read(j)
                e.write(j,x[p])
            supply=delayed[p]
        base=e.node('affine',x[i],3,64)
        air=e.add(e.node('affine',supply,2,0),x[q])
        idx=e.add(e.add(base,air),e.gather(command,heating(i)))
        value=e.gather(idx,[round(a/8) for a in range(-64,65)])
        e.write(slots[i],value)
        result=e.add(result,e.node('affine',value,weights[i],0))
    return e.finish(result)
