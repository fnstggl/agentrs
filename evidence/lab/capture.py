"""Compile numeric predicates, multiplexing and delayed assignments in D01."""
import numpy as np
from bookflow.compile import Emitter
from .graph import check
from .rollup import BINARY

BOUND = 3*3


def validate(tree):
    def leaves(t):
        if type(t) is int:
            check(0<=t<6)
            return 1
        check(type(t) is list and len(t)==3 and type(t[0]) is str and t[0] in BINARY)
        return leaves(t[1])+leaves(t[2])

    if type(tree) is int:
        check(leaves(tree)==1)
        return
    check(type(tree) is list and len(tree)==2)
    for row in tree:
        check(type(row) is list and len(row)==4)
        g,a,p,b = row
        check(leaves(g)<=3 and leaves(p)<=3)
        check(all(type(i) is int and -1<=i<=1 for i in (a,b)))


def build(tree):
    validate(tree)
    e = Emitter()
    _,end = e.clock(2)
    word = e.node('input')
    # The phase before the update is an integer. A Boolean end signal
    # selects the old value on the second word of every two-word row.
    previous = e.cell()
    first = e.read(previous)
    e.write(previous,e.choose(end,first,word))

    def subtract(u,v):
        return e.add(u,e.node('affine',v,-1,0))

    def above(u,v):
        # Both operands are in [-9,9], including both stored readings.
        i = e.add(e.literal(2*BOUND),subtract(u,v))
        predicate = e.gather(i,tuple(int(j>2*BOUND) for j in range(4*BOUND+1)))
        return e.eq(predicate,e.literal(1))

    def expr(t):
        if type(t) is int:
            digit = 7**(t%3)
            return e.gather((first,word)[t//3],tuple(i//digit%7-3 for i in range(343)))
        f = t[0]
        a,b = expr(t[1]),expr(t[2])
        if f=='add':
            return e.add(a,b)
        if f=='sub':
            return subtract(a,b)
        if f=='max':
            return e.choose(above(a,b),a,b)
        return e.choose(above(a,b),b,a)

    if type(tree) is int:
        return e.finish(expr(tree))
    buffers = [e.cell(),e.cell()]
    old = [e.read(c) for c in buffers]+[e.literal(0)]
    values = []
    for c,(gate,ref,payload,fallback) in enumerate(tree):
        active = above(expr(gate),old[ref])
        value = e.choose(active,expr(payload),old[fallback])
        values.append(value)
        e.write(buffers[c],e.choose(end,value,old[c]))
    return e.finish(e.choose(above(*values),*values))


def expression(t,logs):
    if type(t) is int:
        return logs[:,:,t]
    f = (np.add,np.subtract,np.minimum,np.maximum)[BINARY.index(t[0])]
    return f(expression(t[1],logs),expression(t[2],logs))


def trace(tree,x,internal=False):
    validate(tree)
    x = np.asarray(x)
    check(x.dtype.kind=='i' and x.ndim==3 and x.shape[-1]==6)
    if type(tree) is int:
        check(not internal)
        return x[:,:,tree]
    gates,ref,data,miss = zip(*tree)
    g = np.stack([expression(t,x) for t in gates],axis=-1)
    p = np.stack([expression(t,x) for t in data],axis=-1)
    state = np.zeros((len(x),x.shape[1]+1,3),dtype=np.int64)
    take = np.empty(g.shape,dtype=bool)
    for t in range(x.shape[1]):
        old = state[:,t]
        take[:,t] = g[:,t]>old[:,ref]
        state[:,t+1,:2] = np.where(take[:,t],p[:,t],old[:,miss])
    out = state[:,1:,:2].max(2)
    return (out,state[:,:,:2],take) if internal else out
