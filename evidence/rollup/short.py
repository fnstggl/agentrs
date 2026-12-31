"""An affordable fixed library and exact selection on measured trajectories."""
from itertools import product
from lab.rollup import BINARY, UNARY, check, trace
import numpy as np


def library():
    yield from range(6)
    for op, i in product(UNARY,range(6)):
        yield [op,i]
    for op, i, j in product(BINARY,range(6),range(6)):
        yield [op,i,j]
    for f, op, i, j in product(UNARY,BINARY,range(6),range(6)):
        yield [f,[op,i,j]]
        yield [op,[f,i],j]
        yield [op,i,[f,j]]


SHORT = list(library())


def fixed(x,y):
    x,y = np.asarray(x), np.asarray(y)
    values = np.stack([trace(tree,x) for tree in SHORT])
    cost = np.stack([np.abs(values-s*y).sum(axis=(1,2)) for s in (1,-1)],axis=1)
    check(cost.shape == (2340,2))
    best = cost.min(axis=1)
    indexes = [0,int(best[:6].argmin()),int(best.argmin())]
    return dict(zip(('start','raw','fixed'),[SHORT[i] for i in indexes],strict=True)),dict(
        tried=len(SHORT), indices=indexes, losses=cost[indexes].tolist(),
        ties=int((best==best.min()).sum()), distinct=len({v.tobytes() for v in values}))
