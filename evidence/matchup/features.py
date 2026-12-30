"""A time-aware design matrix for public candidate interactions."""
from itertools import combinations
import numpy as np
from lab.graph import check

PAIRS=list(combinations(range(8),2))
LINKS=[(i,j,0) for i,j in PAIRS]+[(p,q,1) for i,j in PAIRS for p,q in [(i,j),(j,i)]]
GROUP=np.array(list(range(28))+[i for i in range(28) for _ in range(2)])
SITES=np.asarray(LINKS)
INDEX={v:j for j,v in enumerate(LINKS)}


def matrix(queries):
    x=np.asarray(queries,dtype=np.int16)
    check(x.ndim==3 and x.shape[1]==2 and x.shape[2] in (5,10) and x.min()>=0 and x.max()<256)
    bits=(x[:,:,:,None]>>np.arange(8,dtype=np.int16))&1
    nominal=bits.sum((2,3))
    co=bits.swapaxes(-1,-2)@bits
    across=bits[:,:,:-1].swapaxes(-1,-2)@bits[:,:,1:]
    i,j,d=SITES.T
    active=np.where(d,across[:,:,i,j],co[:,:,i,j])
    return (nominal[:,0]-nominal[:,1]).astype(np.int16),active[:,0]-active[:,1]


def weights(graph):
    coeff=np.zeros(len(LINKS),np.int16)
    for i,j,d,s in graph:
        check(not coeff[INDEX[i,j,d]] and s in (-1,1))
        coeff[INDEX[i,j,d]]=s
    return coeff


def program(theta):
    return [[*LINKS[j],int(theta[j])] for j in np.flatnonzero(theta)]


def predict(graphs,queries):
    nominal,operation=matrix(queries)
    return (nominal+np.array([weights(g) for g in graphs])@operation.T>=0).astype(np.int8)


def isolate(i,j,d):
    return [[1<<i,1<<j,0,0,0] if d else [(1<<i)|(1<<j),0,0,0,0],[1<<i,0,1<<j,0,0]]


def signals(rows):
    a,b,y=zip(*rows)
    check(a[0]==b[0] and all(k in (0,1) for k in y))
    return 1-y[0],np.asarray(y,np.int16)^(1-y[0])
