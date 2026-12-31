"""Unresolved single replacements on separate synthetic schedules."""
from itertools import permutations
from pathlib import Path
from math import log,sqrt
import ctypes as ct
import json
import sys
import numpy as np

P=np.array(list(permutations(range(4))),dtype='u1')
D=P[(P!=np.arange(4)).all(1)]
C=np.array([x for x in D if not np.array_equal(x[x],np.arange(4))])
ORDERS=(12,14,28,30)
DESIGNS=('arbitrary','permutation','target','cycle')
N=8192
SEED=728947101


def native(path):
    lib=ct.CDLL(str(Path(path).resolve()))
    lib.fibers.argtypes=[ct.c_int]+[ct.c_void_p]*6
    lib.fibers.restype=None
    lib.route.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_bool,ct.c_int,ct.c_int]
    lib.route.restype=ct.c_int
    return lib


def evidence(rng,m):
    index=rng.integers(30,size=(m,9),dtype='u1')
    a=index//5
    letters=np.stack((a,index%5+(index%5>=a)),axis=-1)
    fresh=rng.integers(4,size=(m,2,4,6,4),dtype='u1')
    fresh[:,0]=P[rng.integers(24,size=(m,4,6))]
    return letters,fresh,rng.integers(4,size=(m,2),dtype='u1')


def orders(rng,m,design):
    shape=(m,30,2,6)
    starts=rng.integers(4,size=shape[:2],dtype='u1')
    if design=='permutation':
        x=P[rng.integers(len(P),size=shape)]
    elif design in ('target','cycle'):
        if design=='target':
            x=D[rng.integers(len(D),size=shape)]
        else:
            indices=rng.random(shape).argsort(axis=3)
            x=C[indices]
        x[:,:,0]=np.arange(4)
        # Repeated cycle 0..5 in the final page.
        x[:,np.arange(30),1,np.arange(30)%6]=np.arange(4)
    elif design=='arbitrary':
        x=rng.integers(4,size=shape+(4,),dtype='u1')
    else:
        raise ValueError(design)
    return x,starts


def scan(lib,query,panel):
    x,s=query
    a,f,g=panel
    m=len(x)
    arrays=(x,s,a,f,g)
    if ([u.shape for u in arrays]!=[(m,30,2,6,4),(m,30),(m,9,2),(m,2,4,6,4),(m,2)] or
        not all(u.flags.c_contiguous and u.dtype==np.uint8 for u in arrays)):
        raise ValueError('layout')
    if max(np.max(u) for u in (x,s,f,g))>3 or a.max()>5 or np.any(a[:,:,0]==a[:,:,1]):
        raise ValueError('field')
    out=np.zeros((m,2,9,4,3),'u1')
    lib.fibers(m,*[u.ctypes.data for u in (*arrays,out)])
    if out.min()<1 or out.max()>5 or (out[:,:,:,:,1:]>out[:,:,:,:,0,None]).any():
        raise ValueError('votes')
    return out


def metrics(t):
    size=t[:,:,0].astype(int)
    permutation,arbitrary=(t[:,:,k]/size for k in (1,2))
    vote=(permutation+arbitrary)/2
    options=1+(size-1).sum(1)
    return dict(ambiguous=(options>1).mean(),
                witnessed=((vote<1).any(1)).mean(),recovery_upper=(1/options).mean(),
                entropy_fraction_lower=np.log(size).mean()/log(5),
                perm_ceiling=permutation.mean(),arb_ceiling=arbitrary.mean(),
                paired_ceiling=vote.mean(),by_site_ceiling=vote.mean(0).tolist(),
                unresolved_site=(size>1).mean(0).tolist())


def run(lib):
    rng=np.random.default_rng(SEED)
    data=evidence(rng,N)
    results={}
    for d in DESIGNS:
        out=scan(lib,orders(rng,N,d),data)
        for i,k in enumerate(('Stay','Return')):
            for j,n in enumerate(ORDERS):
                results[f'{d}_{k}_{n}']=metrics(out[:,i,:,j])
    count=len(results)*25
    eps=sqrt(log(2*count/.05)/(2*N))
    return dict(layouts=N,seed=SEED,simultaneous_halfwidth=eps,normalized_metrics=count,
                results=results)


if __name__=='__main__':
    print(json.dumps(run(native(sys.argv[1])),separators=(',',':'),sort_keys=True))
