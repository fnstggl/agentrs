"""Batched proposals using bounded delayed-store graphs. CPU only."""
from collections import Counter
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
from itertools import permutations,product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from lab.graph import check

BASE=np.array([[j,j,0] for j in range(8)],np.int8)
OPTIONS=np.array([[(p,q,d) for d in range(2) for p,q in permutations(range(8),2)
                   if p!=i and q!=i] for i in range(8)],np.int8)
WIDTH=OPTIONS.shape[1]
DEST=np.repeat(np.arange(8),WIDTH)
FEED=OPTIONS.reshape(-1,3)
# Rounded negative log likelihood relative to the most likely error.
# Extended linearly outside the physical support to guide local search.
NLL=np.log(6/np.array([6.,4.,1.]))


@lru_cache(None)
def kernel():
    src=Path(__file__).resolve().with_suffix('.cpp')
    with TemporaryDirectory(prefix='zone-') as d:
        path=Path(d)/'sim.so'
        subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(path)],check=True)
        lib=CDLL(str(path))
    lib.compute.argtypes=[c_int,c_void_p,c_void_p,c_int,c_int,c_void_p,c_void_p,c_void_p]
    lib.compute.restype=c_int
    return lib


def small(data):
    x=np.asarray(data)
    check(x.dtype.kind in 'iu' and x.size and x.min()>=-128 and x.max()<=127)
    return np.ascontiguousarray(x,dtype=np.int8)


def forecast(graphs,weights,tapes,detail=False):
    g,w,u=map(small,(graphs,weights,tapes))
    n=len(g)
    check(g.shape==(n,8,3) and w.shape==(8,) and u.ndim==3 and u.shape[2]==8)
    b,t,_=u.shape
    check(1<=n<=100000 and 1<=b<=1024 and 1<=t<=16 and n*b*t<=30000000)
    out=np.empty((n,b,t),np.int16)
    cells=np.empty((n,b,t,8),np.int8) if detail else None
    check(kernel().compute(n,g.ctypes.data,w.ctypes.data,b,t,u.ctypes.data,
                           out.ctypes.data,cells.ctypes.data if detail else None)==0)
    return (out,cells) if detail else out


def proposals(g):
    batch=np.broadcast_to(g,(len(DEST),8,3)).copy()
    batch[np.arange(len(DEST)),DEST]=FEED
    return batch


def losses(delta,noisy):
    residual=np.abs(np.asarray(delta,dtype=np.int32))
    sq=(residual*residual).sum((-1,-2))
    if not noisy:
        return np.where(sq==0,0,1000000+sq)
    # 10^6 separates feasible from infeasible likelihoods. Compare
    # approximate fits outside support by squared residual.
    near=(residual<=2).all((-1,-2))
    score=NLL[np.minimum(residual,2)].sum((-1,-2))
    return np.where(near,score,1000000+sq)


class Trial:
    def __init__(self,rows,weights,noisy):
        x,y=zip(*rows)
        self.u=small(x)
        self.w=small(weights)
        v=np.asarray(y,np.int32)
        check(v.shape==(len(rows),self.u.shape[1]+1) and np.all(v[:,0]==v[0,0]))
        self.y=v[:,1:]-v[:,:1]
        self.noisy=noisy
        self.meter=Counter()

    def score(self,graphs,detail=False):
        n=len(graphs)
        self.meter.update(proposals=n,frames=n*self.y.size)
        pred=forecast(graphs,self.w,self.u,detail)
        if detail:
            out,cells=pred
            return losses(out-self.y,self.noisy),out,cells
        return losses(pred-self.y,self.noisy)
