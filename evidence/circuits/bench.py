"""Ten independently settable elements. Host solves nodal balance for a
unit current. Only the scalar reading and the public settings leave the host.
"""
import numpy as np
from functools import lru_cache
from itertools import product
D=10
X=np.array(list(product([1.,4.],repeat=D)))

def tree(seed,n=D):
    rng=np.random.default_rng(seed)
    items=list(map(int,rng.permutation(n)))
    while len(items)>1:
        i=int(rng.integers(len(items)-1))
        items[i:i+2]=[(int(rng.integers(2)),*items[i:i+2])]
    return items[0]

def net(t):
    edges={}
    def wire(q,a,b):
        if isinstance(q,int):
            edges[q]=(a,b)
            return
        op,l,r=q
        if op:
            wire(l,a,b)
            wire(r,a,b)
        else:
            c=len(names)
            names.append(c)
            wire(l,a,c)
            wire(r,c,b)
    names=[0,1]
    wire(t,1,0)
    return edges,len(names)

def response(t,x):
    e,n=net(t)
    assert sorted(e)==list(range(x.shape[1]))
    B=np.zeros((len(e),n))
    for i,(a,b) in e.items():
        B[i,a]=1
        B[i,b]=-1
    G=B[:,1:].T@(B[None,:,1:]/x[:,:,None])
    return np.linalg.inv(G)[:,0,0]

def initial(seed):
    # Inputs 0 and 1 move together. Same first eight readings on paired wirings.
    rng=np.random.default_rng(seed)
    support=np.flatnonzero(X[:,0]==X[:,1])[1:-1]
    return [0,len(X)-1,*map(int,rng.choice(support,6,replace=False))]

def swap(t):
    if isinstance(t,int):return 1-t if t<2 else t
    return t[0],swap(t[1]),swap(t[2])

def source(seed):
    rng=np.random.default_rng(seed)
    scale,offset=float(rng.uniform(.5,2)),float(rng.uniform(-2,2))
    for _ in range(200):
        a=tree(int(rng.integers(10**8)))
        b=swap(a)
        v,w=[response(t,X) for t in (a,b)]
        if np.mean(np.abs(v-w))>.025*v[0]:break
    else:raise ValueError(seed)
    # Fixed digital resolution on the meter, noisy readings not claimed.
    return [(t,np.round(r*scale+offset,6)) for t,r in ((a,v),(b,w))]
