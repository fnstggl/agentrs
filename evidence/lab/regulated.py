"""Emit a signed gated recurrence using ordinary bounded integer operations."""
from math import tanh,floor,copysign
from bookflow.compile import Emitter
from .graph import check


def quantize(i):
    z=32*tanh(i/512)
    return int(copysign(floor(abs(z)+.5),z))


PRODUCT=tuple(g*z for g in range(-64,65) for z in range(-32,33))
CURVE=tuple(quantize(i) for i in range(-3072,3073))


def build(weights,output=1):
    check(type(weights) is list and len(weights)==18 and type(output) is int and output in (-1,1))
    check(all(type(q) is list and len(q)==3 and all(type(c) is int and -32<=c<=32 for c in q)
              for q in weights))
    e=Emitter()
    x=e.node('input')
    cell=e.cell()
    bias=e.gather(x,[weights[j//2][0]*(2*(j%2)-1) for j in range(36)])
    carry=e.gather(x,[weights[j//2][1] for j in range(36)])
    change=e.gather(x,[weights[j//2][2]*(2*(j%2)-1) for j in range(36)])
    gate=e.add(carry,change)
    address=e.add(e.node('affine',gate,65,64*65+32),e.read(cell))
    value=e.gather(address,PRODUCT)
    where=e.add(e.node('affine',bias,32,3072),value)
    new=e.gather(where,CURVE)
    e.write(cell,new)
    return e.finish(e.node('affine',new,output,0))
