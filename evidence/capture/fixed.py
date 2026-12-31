"""Exhaustive single-input triggers and payloads. All proposals see the same tape."""
from itertools import product
import numpy as np
from lab.graph import check

INDICES = np.asarray(list(product(range(6),repeat=4)),dtype=int).T
WIDTH = INDICES.shape[1]


def tree(i):
    check(type(i) is int and 0<=i<6+2*WIDTH)
    if i<6:
        return i
    mode,pair = divmod(i-6,WIDTH)
    a,b,c,d = INDICES[:,pair].tolist()
    if mode==0:
        return [[a,1,b,0],[c,0,d,1]]
    return [[a,-1,b,1],[c,-1,d,0]]


def values(x):
    check(x.shape[1:]==(8,6) and x.dtype.kind=='i' and x.min()>=-3 and x.max()<=3)
    data = np.ascontiguousarray(x.transpose(2,0,1),dtype=np.int16)
    z = np.empty((6+2*WIDTH,len(x),8),dtype=np.int16)
    z[:6] = data
    a,b,c,d = INDICES
    for mode in (0,1):
        i = 6+mode*WIDTH
        u = v = np.zeros((WIDTH,len(x)),dtype=np.int16)
        for t in range(8):
            r = data[:,:,t]
            if mode==0:
                u,v = np.where(r[a]>v,r[b],u),np.where(r[c]>u,r[d],v)
            else:
                u,v = np.where(r[a]>0,r[b],v),np.where(r[c]>0,r[d],u)
            z[i:i+WIDTH,:,t] = np.maximum(u,v)
    return z


def fit(x,y):
    z = values(np.asarray(x))
    target = np.asarray(y)
    check(z.shape[1:]==target.shape and target.dtype.kind=='i')
    cost = np.stack([np.abs(target-s*z).sum((1,2)) for s in (1,-1)],1)
    loss = cost.min(axis=1)
    indices = [0,int(loss[:6].argmin()),int(loss.argmin())]
    graphs = {a:tree(i) for a,i in zip(('start','raw','fixed'),indices,strict=True)}
    return graphs,dict(tried=len(z),indices=indices,errors=cost[indices].tolist(),
                       ties=int((loss==loss.min()).sum()),
                       distinct=len({a.tobytes() for a in z}))
