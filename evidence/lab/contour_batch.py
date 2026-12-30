"""Independent batch control: exploit that ordered selectors always return
one observed channel. No proposal history, trees or circuit generation used
for filtering. Frozen hand-written lattice library, arbitrary bindings.
"""
import numpy as np
from itertools import combinations
from .graph import check

# Work on code IDs. Orient the order so the first table returns the high one.
def order(T):
    high,low=T
    rank=np.array([(row==i).sum()-1 for i,row in enumerate(high)])
    a,b=np.indices((11,11))
    if not (len(set(rank))==11 and
            np.array_equal(high,np.where(rank[a]>rank[b],a,b)) and
            np.array_equal(low,np.where(rank[a]<rank[b],a,b))):
        return None
    return rank

def hit(A,y):
    # Enumerate ALL distinct triples covering every label with bit masks.
    mask=((A.T==y).astype(np.int64)@(1<<np.arange(len(y),dtype=np.int64)))
    all_=(1<<len(y))-1
    i,j=np.triu_indices(64,1)
    need=all_^(mask[i]|mask[j])
    # For a pair the third must cover the first uncovered row.
    # Vectorized intersection over the entire 41664-set domain.
    allowed=((need[:,None]&mask)==need[:,None])&(np.arange(64)>j[:,None])
    p,k=np.nonzero(allowed)
    return np.stack([i[p],j[p],k],1)

def models(q):
    a,b,c=q
    mn,mx=np.minimum,np.maximum
    yield a,0
    yield b,1
    yield c,2
    for i,j in combinations(range(3),2):
        yield mx(q[i],q[j]),(0,i,j)
        yield mn(q[i],q[j]),(1,i,j)
    yield mx(mx(a,b),c),(0,(0,0,1),2)
    yield mn(mn(a,b),c),(1,(1,0,1),2)
    for i in range(3):
        j,k=(i+1)%3,(i+2)%3
        yield mx(q[i],mn(q[j],q[k])),(0,i,(1,j,k))
        yield mn(q[i],mx(q[j],q[k])),(1,i,(0,j,k))
    yield np.sort(q,axis=0)[1],(0,(1,0,1),(1,2,(0,0,1)))

def wire(t,w):
    return int(w[t]) if type(t)==int else (t[0],wire(t[1],w),wire(t[2],w))

def batch(T,X,Y,donor):
    r=order(T)
    if r is None:return donor,0,0
    A=np.asarray(X)
    idx=r[A]
    tests=0
    for flip in (False,True):
        y=10-np.array(Y) if flip else np.asarray(Y)
        tri=hit(A,y)
        tests+=41664
        if not len(tri):continue
        for v,t in models(idx.T[tri.T]):
            tests+=len(tri)
            ok=np.flatnonzero((v==r[y]).all(1))
            if len(ok):return wire(t,tri[ok[0]]),tests,len(tri)
    return donor,tests,0
