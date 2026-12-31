"""Meter side only. The public offer never includes a training world's settings."""
import numpy as np
from .records import require


def draw(seed,batch):
    r=np.random.default_rng(seed)
    width=int(r.integers(3,6))
    n=width*4
    groups=r.random((batch,n)).argsort(1)//width
    life=r.integers(2,4,(batch,1))
    refresh=r.integers(2,size=(batch,1)).astype(bool)
    sign=1-2*r.integers(2,size=(batch,1))
    def meter(x):
        rows=np.arange(batch)[:,None]
        charges=respond(groups,life,refresh,x)
        noise=(r.random(charges.shape)<.1)*r.integers(1,9,charges.shape)
        return sign*((charges+noise)%9)
    x=orders(r,batch,n)
    y=meter(x)
    ids=r.random((batch,8,n)).argsort(2)[:,:,:2]
    test=probes(ids)
    used=False
    def validate():
        nonlocal used
        require(not used,'extra trial')
        used=True
        return meter(test)
    return (n,x,y,ids,test),validate


def respond(groups,life,refresh,x):
    batch,count,_=x.shape
    b=np.arange(batch)[:,None]
    c=np.arange(count)
    last=np.full((batch,count,4),-5)
    now=np.zeros((batch,count),int)
    total=np.zeros_like(now)
    for word in x.transpose(2,0,1):
        now+=word%4+1
        g=groups[b,word//4]
        prev=last[b,c,g]
        pay=now-prev>life
        total+=pay
        last[b,c,g]=np.where(pay|refresh,now,prev)
    return total


def orders(r,batch,n):
    # The same public alphabet, delays and openings as on the larger system.
    k=16
    x=r.integers(4*n,size=(batch,k,8))
    ids=r.random((batch,k,n)).argsort(2)
    mode=r.integers(6,size=(batch,1))
    v=r.integers(6,size=(batch,k))
    v=np.where(mode==5,v,mode)
    for j,shape in enumerate(((3,4,11,12,11,12,19,16),
                              (1,5,9,5,13,5,13,5),
                              (0,4,8,1,4,8,13,17),
                              (0,5,8,0,12,4,9,0),
                              (0,4,9,0,4,12,8,0))):
        u=np.array(shape)
        x[v==j]=(4*ids[:,:,u//4]+u%4)[v==j]
    # A fraction of orders have no repeated shape.
    choose=r.random((batch,k))<.25
    x[choose]=r.integers(4*n,size=(int(choose.sum()),8))
    x[:,0]=3
    x[:,1]=[3,0]*4
    x[:,2]=1
    return x


def probes(ids):
    # Prefixes a and b, common continuation a. Four isolated repetitions.
    a,b=ids.transpose(2,0,1)
    test=np.empty((*a.shape,2,8),int)
    test[:,:,0,0::2]=4*a[:,:,None]+3
    test[:,:,1,0::2]=4*b[:,:,None]+3
    test[:,:,:,1::2]=4*a[:,:,None,None]
    test[:,-1,1]=4*a[:,-1,None]+1
    return test.reshape(len(a),16,8)


def gains(replies):
    # Relative utility measured against independently acquired anchors.
    a,b=np.abs(replies[:,::2]),np.abs(replies[:,1::2])
    anchor=np.minimum(4,abs(a-b))
    delta=np.minimum(4,abs(8-b))-anchor
    delta[:,-1]=anchor[:,-1]-np.minimum(4,abs(1-b[:,-1]))
    return delta.astype('f')*.25
