"""Public development generator. The only answer supplied is a scalar."""
from graphlib import TopologicalSorter
import numpy as np

def project(seed,kind):
    r=np.random.default_rng(seed)
    order=r.permutation(10).tolist()
    if kind=='practice':
        adj=np.triu(r.random((10,10))<r.uniform(.12,.55),1)
    elif kind=='relay':
        level=np.array([0]*3+[1]*4+[2]*3)
        adj=(level[None,:]-level[:,None]==1)&(r.random((10,10))<.61)
    elif kind=='fork':
        adj=np.triu(r.random((10,10))<.18,1)
        adj[:5,5]=True
        adj[5,6:]=True
    else:
        assert kind in ('serial','offset')
        adj=np.eye(10,k=1,dtype=bool)
    parents={a:[order[b] for b in np.flatnonzero(adj[:,i])] for i,a in enumerate(order)}
    topo=list(TopologicalSorter(parents).static_order())
    offset=9 if kind=='offset' else 0
    def answer(word):
        assert len(word)==10 and all(0<=d<=31 and int(d)==d for d in word)
        out={}
        for a in topo:out[a]=int(word[a])+max((out[b] for b in parents[a]),default=0)
        return max(out.values())+offset
    return answer

def inputs(seed):
    rng=np.random.default_rng([677,seed])
    return ([0]*10,)+tuple(rng.integers(1,32,(7,10)).tolist()),rng.integers(1,32,(16,10)).tolist(),rng.integers(1,32,(192,10)).tolist()
