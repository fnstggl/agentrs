"""Development host. Six jobs take 0..3 ticks. Return one elapsed time.
An alternative may wait for both jobs, accept the first completion, use
the idle gap or run jobs sequentially. Hidden assignment, no partial times.
"""
from itertools import product
import numpy as np
ALL=np.array(list(product(range(4),repeat=6)),int)[:,::-1].copy()

def make(seed):
    w=np.random.default_rng(seed).permutation(6)
    a,b,c,d,e,f=ALL[:,w].T
    # At commissioning e=b and f=d, alternate logics are indistinguishable.
    s=np.maximum(a,b)+np.minimum(c,d)
    alt=np.maximum(a,e)+np.minimum(c,f)
    diff=abs(np.maximum(a,e)-np.maximum(a,b))
    gap=abs((c+d)-(c+f))
    joint=np.maximum(s,alt)
    return dict(keep=s,reverse=9-s,reroute=alt,join=joint,
                mixed=np.maximum(a,np.minimum(b,e))+np.minimum(c,np.maximum(d,f)),
                double=np.maximum(np.maximum(a,b),e)+np.minimum(np.minimum(c,d),f),
                delay=s+np.maximum(diff,gap),
                nested=np.maximum(a,b)+np.minimum(c,d)+abs(e-b)+abs(f-d)),w

def task(seed,kind):
    vals,w=make(seed)
    y=vals[kind]
    rng=np.random.default_rng(seed+72000)
    X=ALL[:,w]
    prefix=np.flatnonzero((X[:,4]==X[:,1])&(X[:,5]==X[:,3]))
    ids=rng.choice(prefix,8,replace=False)
    return list(zip(ids.tolist(),y[ids].tolist())),y
