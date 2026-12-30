"""Finite D01 arithmetic. No target tables or dynamic code."""
from functools import lru_cache
from bookflow.compile import Emitter
from lab.graph import check


def encode(row):
    check(len(row)==5 and all(type(q) is int and -2<=q<=2 for q in row))
    return sum((v+2)*5**i for i,v in enumerate(row))


@lru_cache(None)
def channel(j):
    return tuple((p//5**j%5-2)*(4 if j==0 else 2) for p in range(3125))


@lru_cache(None)
def combine(operation):
    def bounded(v,u):
        if operation==0:
            w=v+u
        elif operation==1:
            w=v-u
        else:
            w=round(v*(8+(u if operation==2 else -u))/8)
        return max(-12,min(12,w))
    return tuple(bounded(v,u) for v in range(-12,13) for u in range(-8,9))


def build(program):
    check(len(program)<=8)
    e=Emitter()
    x=e.node('input')
    v=e.gather(x,channel(0))
    state={}
    for j,mode,op in program:
        check(all(type(i) is int for i in (j,mode,op)))
        check(1<=j<=4 and 0<=mode<4 and 0<=op<4)
        u=z=e.gather(x,channel(j))
        if mode:
            key=(j,int(mode==3))
            if key not in state:
                cell=e.cell()
                state[key]=r=e.read(cell)
                update=z
                if mode==3:
                    index=e.node('affine',e.add(r,z),1,8)
                    update=e.gather(index,[round(i/2) for i in range(-8,9)])
                e.write(cell,update)
            r=state[key]
            u=e.add(z,e.node('affine',r,-1,0)) if mode==1 else r
        address=e.add(e.node('affine',v,17,12*17+8),u)
        v=e.gather(address,combine(op))
    return e.finish(v)
