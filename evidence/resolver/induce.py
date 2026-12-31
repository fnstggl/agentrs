"""Predict with syntactic hypotheses given purchased flag bits only."""
import ctypes as ct
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import numpy as np
from work.route import require
from .interface import validate
from .syntax import rules


@lru_cache(1)
def lib():
    file = Path(__file__).resolve().parents[1]/'work'/'.cache'/'resolver'/'grammar.so'
    native = ct.CDLL(str(file))
    i,p = ct.c_int,ct.c_void_p
    native.answers.argtypes=[i,p,p,i,i,p,p]
    native.marginal.argtypes=[i,i,i,i,p,p]
    native.answers.restype=native.marginal.restype=i
    return native


@lru_cache(None)
def dictionary(width,size):
    masks = [sum(1<<j for j in u) for u in combinations(range(width),size)]
    return tuple((r,m) for r in rules() for m in masks)


def forecast(words,terms):
    a = np.ascontiguousarray(np.array(terms,dtype=np.int32).T)
    require(a.shape==(2,len(terms)),'terms')
    n,m = len(words),max(1,max(map(len,words)))
    z = np.full((n,m),20,dtype=np.int32)
    for i,w in enumerate(words):
        validate(w,18)
        z[i,:len(w)] = w
    out = np.empty((n,len(terms)),dtype=np.int8)
    require(lib().answers(len(terms),a[0].ctypes.data,a[1].ctypes.data,n,m,z.ctypes.data,
                          out.ctypes.data)==0,'offer calculation')
    return out


def inference(seen,labels,k):
    n = len(labels)
    p = len(rules())
    require(1<=n<=32 and seen.shape[0]==n and seen.shape[1]%p==0 and k in (2,3),
            'version matrix')
    q = seen.shape[1]//p
    hit = (seen==np.array(labels)[:,None])
    bits = np.ascontiguousarray((1<<np.arange(n,dtype=np.uint32))@hit.astype(np.uint32))
    v = np.empty((p,2,q))
    require(lib().marginal(p,q,n,k,bits.ctypes.data,v.ctypes.data)==0,'integration')
    return v


def component(x,z,labels,k):
    v = inference(z,labels,k)
    plain = int([w[0]%2 if w else 0 for w in x]==list(labels))
    return np.r_[plain,v.sum(axis=2).ravel()],v


def regularized(weights,n):
    # The escape distribution supplies no item information or score.
    return .99*weights+.01*(.5**(n-1))


def em(likelihood):
    m = likelihood.shape[1]
    start = np.full(m,1/m)
    history = [start.tolist()]
    w = start
    for _ in range(32):
        z = likelihood*w
        z /= z.sum(axis=1,keepdims=True)
        w = z.sum(axis=0)+.25
        w /= w.sum()
        history.append(w.tolist())
    return dict(weights=w.tolist(),history=history,
                fit=float(np.log(likelihood@w).sum()))
