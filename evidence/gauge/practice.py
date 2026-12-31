"""Analog practice installations. The learning interface receives only token and reply arrays."""
import numpy as np
from .records import canonical,digest,require
from .port import OPEN,price

BATCH=100


def schedule(group,index):
    rng=np.random.default_rng([1198001,group,index])
    a=rng.integers(36,size=(BATCH,32,8),dtype=np.int16)
    ids=rng.random((BATCH,4,8)).argsort(-1).reshape(BATCH,32)
    flag=rng.integers(4,size=a.shape)
    local=4*ids[:,:,None]+flag
    anchor=rng.random(a.shape)<.19
    local=np.where(anchor,32+flag,local)
    a[::2]=local[::2]
    a[:,:2]=OPEN
    return a


def replies(x,group,index):
    rng=np.random.default_rng([1198002,group,index])
    n=len(x)
    g=rng.choice([-1.,1.],(n,9))*rng.uniform(.29,.94,(n,9))
    g[:,8]=.81
    a=rng.uniform(.39,.61,n)
    b=rng.choice([-1.,1.],n)*rng.uniform(.3,.37,n)
    kind=rng.integers(4,size=n)
    leak=np.where(kind==0,0.,rng.uniform(.34,.92,n))
    w=np.where(kind==2,rng.uniform(-.4,.4,n),0.)
    shift=rng.uniform(.35,.68,n)
    change=rng.uniform(.36,.93,n)
    report=rng.random(x.shape)
    z=np.zeros(x.shape[:2])
    y=np.empty(x.shape,dtype=np.int8)
    for t,v in enumerate(x.transpose(2,0,1)):
        val=g[np.arange(n)[:,None],v//4]*(2*(v%2)-1)
        gate=(kind[:,None]==3)&(v%4>=2)
        gain=np.where(gate,shift[:,None]+change[:,None]*val,leak[:,None]+w[:,None]*val)
        z=np.clip(np.where(gate,0,val)+z*gain,-1.,1.)
        y[:,:,t]=report[:,:,t]<a[:,None]+b[:,None]*z
    return y


def batch(group,index):
    x=schedule(group,index)
    y=replies(x,group,index)
    require(x.shape==y.shape==(BATCH,32,8) and x.min()>=0 and x.max()<36,'practice')
    return x,y,dict(index=index,orders=digest(x.tobytes()),replies=digest(y.tobytes()),
                    cases=BATCH,charge={k:BATCH*v for k,v in price(32).items()})
