"""Independent conductance solver for passive terminals and attached loads."""
from itertools import product
import numpy as np

PAIRS=[(0,1),(0,2),(1,2)]
# All five resistances adjustable. 0,1,2 are accessible terminals.
LAYOUTS={
 'bridge':[(0,1),(0,3),(1,3),(1,2),(2,3)],
 'ring':[(0,3),(3,1),(1,4),(4,2),(2,0)],
 'tap':[(0,1),(1,3),(3,0),(3,4),(4,2)],
 'tree':[(0,3),(3,4),(1,4),(4,5),(5,2)]}
SETTINGS=np.array(list(product((1.,2.,4.),repeat=5)))
LOADS=np.array(list(product((1.,2.,4.),repeat=2)))

def draw(seed,kind):
    rng=np.random.default_rng(seed)
    edges=[LAYOUTS[kind][i] for i in rng.permutation(5)]
    ports=tuple(map(int,rng.permutation(3)))
    return edges,ports

def ohms(edges,x,s,t):
    count=1+max(max(e) for e in edges)
    B=np.zeros((len(edges),count))
    for i,(a,b) in enumerate(edges):
        B[i,a],B[i,b]=1.,-1.
    C=np.delete(B,t,axis=1)
    L=C.T@(C[None,:,:]/x[:,:,None])
    j=s-int(s>t)
    return np.linalg.inv(L)[:,j,j]

def bare(edges,x):
    return np.stack([ohms(edges,x,s,t) for s,t in PAIRS],1)

def loaded(edges,ports,x):
    i,j,k=ports
    sink=max(max(e) for e in edges)+1
    return ohms(edges+[(j,sink),(k,sink)],x,i,sink)

def grid():
    return np.c_[np.repeat(SETTINGS,len(LOADS),0),np.tile(LOADS,(len(SETTINGS),1))]
