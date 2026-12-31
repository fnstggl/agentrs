"""Induce a short expression and intervene on its immediate computations."""
from functools import lru_cache
from itertools import product
from random import Random
import numpy as np
from .rollup import BINARY, UNARY, trace, check, orientation

ACTIONS = ([i for i in range(6)] +
           [[f,i] for f,i in product(UNARY,range(6))] +
           [[f,i,j] for f,i,j in product(BINARY,range(6),range(6)) if f=='sub' or i<=j])


def common():
    r = Random(9419102)
    return [[[r.randrange(-3,4) for _ in range(6)] for _ in range(8)] for _ in range(2)]


def observations(i):
    r = Random(9519102+i)
    start = [[[0]*6 for _ in range(8)], [[3]*6]+[[0]*6 for _ in range(7)]]
    return start+common()+[[[r.randrange(-3,4) for _ in range(6)] for _ in range(8)] for _ in range(28)]


@lru_cache(None)
def trees(leaves,windows):
    data = []
    if leaves == 1 and windows == 0:
        return tuple(range(6))
    if windows:
        for child in trees(leaves,windows-1):
            data.extend([f,child] for f in UNARY)
    for left in range(1,leaves):
        for a in range(windows+1):
            right,b = leaves-left,windows-a
            for i,x in enumerate(trees(left,a)):
                for j,y in enumerate(trees(right,b)):
                    data.extend([f,x,y] for f in BINARY
                                if f == 'sub' or (left,a,i) <= (right,b,j))
    return tuple(data)


def address(arr):
    raw = arr.astype('i1')
    return min(raw.tobytes(),(-raw).tobytes())


def index():
    x = np.array(common())
    idx = {}
    for n in (1,2,3):
        for u in (0,1):
            for t in trees(n,u):
                idx.setdefault(address(trace(t,x)),[]).append(t)
    return idx


def recover(idx,x,y):
    bucket = idx.get(address(y[2:4]),[])
    selected = None
    viable = 0
    for t in bucket:
        out = trace(t,x)
        s,err = orientation(out,y)
        if min(err)==0:
            viable += 1
            if selected is None:
                selected = t,s
    return selected,len(bucket),viable


def sites(tree,path=()):
    if type(tree) is int:
        return
    if all(type(child) is int for child in tree[1:]):
        yield path
    for j,child in enumerate(tree[1:],1):
        yield from sites(child,path+(j,))


def plug(tree,path,replacement):
    if not path:
        return replacement
    out = tree.copy()
    out[path[0]] = plug(tree[path[0]],path[1:],replacement)
    return out


def batch(tree,site,x):
    """All counterfactual programs on the same logs, replacing one immediate subtree."""
    a = np.stack([trace(t,x) for t in ACTIONS])
    check(a.shape == (135,len(x),x.shape[1]))
    contexts = []
    for j in site:
        contexts.append((tree,j))
        tree = tree[j]
    for parent,side in reversed(contexts):
        op = parent[0]
        if op in BINARY:
            b = trace(parent[3-side],x)
            f = (np.add,np.subtract,np.minimum,np.maximum)[BINARY.index(op)]
            a = f(a,b) if side==1 else f(b,a)
        else:
            z = a.reshape(-1,x.shape[1],1)
            a = trace([op,0],z).reshape(a.shape)
    return a


def predict_replacements(tree,site,x,y):
    check(len(x)==32 and len(y)==16)
    z = batch(tree,site,x)
    first = z[:,:16]
    plus = np.abs(first-y).sum(axis=(1,2))
    minus = np.abs(-first-y).sum(axis=(1,2))
    sign = np.where(plus<=minus,1,-1)
    return sign,sign[:,None,None]*z[:,16:]
