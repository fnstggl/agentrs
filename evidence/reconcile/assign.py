"""Exact structured assignment for an additive log-score table."""
import ctypes as ct
from functools import lru_cache
from math import comb
import os

import numpy as np


@lru_cache(maxsize=1)
def _native():
    fn=ct.CDLL(os.environ["RECONCILE_ASSIGN_LIB"]).reconcile_assign
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*5
    fn.restype=ct.c_int
    return fn


def work(d=9,dimension=3,marginal=False):
    """Graph sizes and worst-case passes per call, excluding topology setup."""
    if not 1<=d<=9 or dimension not in (2,3):
        raise ValueError("expected d in 1..9 and a square or cubic table")
    r=dimension-1
    states=sum(comb(d,k)**r for k in range(d+1))
    edges=sum((comb(d,k)*(d-k))**r for k in range(d))
    return dict(states=states,transitions=edges,full_passes=3 if marginal else 1,
                traceback_bound=sum(i**r for i in range(1,d+1)))


def fit(log_weights,marginal=False):
    """Return p, q or [], max score, optional log partition and edge marginals.

    A cell is indexed by [j,p[j]] or [j,p[j],q[j]]. A negative infinity
    forbids that edge. A table without a feasible assignment raises ValueError.
    """
    z=np.asarray(log_weights)
    if (z.ndim not in (2,3) or not 1<=z.shape[0]<=9 or len(set(z.shape))!=1
        or z.dtype.kind not in "fiu" or type(marginal) is not bool):
        raise ValueError("expected a real square or cubic table and boolean marginal")
    z=np.require(z,dtype=np.float64,requirements=["C","A"])
    n=len(z)
    p=np.empty(n,np.int32)
    q=np.empty(n,np.int32)
    scores=np.empty(2,np.float64)
    post=np.empty_like(z) if marginal else None
    status=_native()(n,z.ndim,z.ctypes.data,p.ctypes.data,q.ctypes.data,scores.ctypes.data,
                     post.ctypes.data if marginal else None)
    if status==1:
        raise ValueError("no feasible assignment")
    if status==2:
        raise ValueError("invalid or out-of-range weight")
    if status:
        raise RuntimeError("assignment consistency check failed")
    return (p.tolist(),q.tolist() if z.ndim==3 else [],float(scores[0]),
            float(scores[1]) if marginal else None,post)
