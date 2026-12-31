"""Unsigned interval update programs. All expressions use the same ordinary D01 nodes."""
import numpy as np
from bookflow.compile import Emitter
from .graph import check
from .rollup import BINARY
from .capture import expression

MAX_SIGNAL = 9
MAX_TICKS = 13
WIDTH = MAX_SIGNAL*(MAX_TICKS+1)


def validate(tree):
    def valid(t,room):
        check(room>=1)
        if type(t) is int:
            check(0<=t<6)
            return 1
        check(type(t) is list and len(t)==3 and type(t[0]) is str and t[0] in BINARY)
        a = valid(t[1],room-1)
        return a+valid(t[2],room-a)
    if type(tree) is int:
        valid(tree,1)
        return
    check(type(tree) is list and len(tree)==6)
    for e in tree[:4]:
        valid(e,3)
    check(type(tree[4]) is int and -1<=tree[4]<=1)
    check(type(tree[5]) is int and -1<=tree[5]<=2)


def build(tree):
    validate(tree)
    e = Emitter()
    phase,end = e.clock(2)
    word = e.node('input')
    first = e.latch(e.eq(phase,e.literal(0)),word)

    def diff(a,b):
        return e.add(a,e.node('affine',b,-1,0))

    def above(a,b):
        # A row expression minus an interval total is bounded by 9+117.
        i = e.add(e.literal(WIDTH),diff(a,b))
        return e.eq(e.gather(i,(0,)*(WIDTH+1)+(1,)*WIDTH),e.literal(1))

    def term(t):
        if type(t) is int:
            return e.gather((first,word)[t//3],tuple(i//7**(t%3)%7-3 for i in range(343)))
        u,v = term(t[1]),term(t[2])
        if t[0]=='add':
            return e.add(u,v)
        if t[0]=='sub':
            return diff(u,v)
        yes,no = (u,v) if t[0]=='max' else (v,u)
        return e.choose(above(u,v),yes,no)

    if type(tree) is int:
        return e.finish(term(tree))
    a,b = e.cell(),e.cell()
    left,right = e.read(a),e.read(b)
    zero = e.literal(0)
    g,p,h,q = map(term,tree[:4])
    r,s = tree[4:]
    load = above(g,(left,right,zero)[r])
    u = e.choose(load,p,e.add(left,p))
    restart = above(h,(left,right,u,zero)[s])
    v = e.choose(restart,q,e.add(right,q))
    e.write(a,e.choose(end,u,left))
    e.write(b,e.choose(end,v,right))
    return e.finish(diff(u,v))


def trace(tree,logs,internal=False):
    validate(tree)
    x = np.asarray(logs)
    check(x.ndim==3 and x.shape[2]==6 and x.dtype.kind=='i' and 1<=x.shape[1]<=MAX_TICKS)
    check(x.min()>=-3 and x.max()<=3)
    if type(tree) is int:
        check(not internal)
        return x[:,:,tree]
    signals = np.stack([expression(t,x) for t in tree[:4]],axis=0)
    r,s = tree[4:]
    z = np.zeros((len(x),x.shape[1]+1,2),dtype=np.int64)
    decisions = np.zeros((len(x),x.shape[1],2),dtype=bool)
    for j in range(x.shape[1]):
        g,p,h,q = signals[:,:,j]
        a,b = z[:,j].T
        start = g>(a,b,0)[r]
        u = p+np.where(start,0,a)
        reset = h>(a,b,u,0)[s]
        v = q+np.where(reset,0,b)
        z[:,j+1,0],z[:,j+1,1] = u,v
        decisions[:,j,0],decisions[:,j,1] = start,reset
    y = z[:,1:,0]-z[:,1:,1]
    return (y,z,decisions,signals) if internal else y
