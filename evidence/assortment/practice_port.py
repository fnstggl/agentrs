"""Draw training orders and return only the public tape for four consumers."""
import sys
import numpy as np
from .records import measure,pack,commit_once,path,canonical,digest,require


def responses(x,preference,sticky,code):
    # One fresh offer at each tick. Resolve in priority order.
    b,n,_=x.shape
    chosen=np.full((b,n,4),8)
    for offer in x.transpose(2,0,1):
        menu=offer[:,:,None,None]>>preference[:,None]&1
        high=np.take_along_axis(np.broadcast_to(preference[:,None],menu.shape),
                                menu.argmax(3)[...,None],axis=3)[...,0]
        chosen=np.where(sticky[:,None,None] & (offer[:,:,None]>>chosen),chosen,high)
    shown=(chosen+code[:,None,None])%8
    return (shown[...,None]==np.arange(8)).sum(2).astype('u1')


def batch(h,b):
    rng=np.random.default_rng([823191,h,b])
    rank=rng.permuted(np.broadcast_to(np.arange(8),(20,4,8)),axis=-1)
    sticky=rng.integers(2,size=20)
    c=rng.integers(8,size=20)
    x=np.empty((20,24,3),int)
    x[:,:4]=[[1]*3,[2]*3,[1,1,255],[2,2,255]]
    x[:,4:]=rng.integers(1,256,size=(20,20,3))
    return x.astype('u1'),responses(x,rank,sticky,c)


def data(h):
    rows=[]
    for b in [*range(500),*range(600,605)]:
        x,y=batch(h,b)
        require((y.sum(2)==4).all(),'training counts')
        rows.append(dict(batch=b,before=digest(x.tobytes()),
                         x=x.tobytes().hex(),y=y.tobytes().hex()))
    return rows


def collect(h):
    p=path('practice-'+str(h))
    if p.exists():
        return
    rows,c=measure(data,h)
    count=len(rows)*20
    out=dict(h=h,batches=rows,cost=c,episodes=count,orders=count*24,
             settings=count*24*24,moves=count*120,bins=count*24*8,
             sha=digest(canonical(rows)))
    commit_once(p,pack(out))


if __name__=='__main__':
    for j in sys.argv[1:]:
        collect(int(j))
