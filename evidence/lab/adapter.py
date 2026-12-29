"""Format-only conversion of the public console. Handles encode identity by incidence.
The model sees neither absolute handle numbers nor any pair or wiring features.
"""
import numpy as np
from .schema import require

F=9
A=6


def encode(v,pad=None):
    items=v.items
    n=len(items)
    k=len(v.legal)
    p=k if pad is None else pad
    require(p>=k)
    rows=np.asarray([r for _,r in items],np.float32)
    ids={h:i for i,(h,_) in enumerate(items)}
    y=rows[:,1:]
    t=y.shape[1]
    x=np.zeros((n,t,F),np.float32)
    x[:,:,1]=y>=0
    x[:,:,0]=(2*y-1)*x[:,:,1]
    x[:,:,2]=rows[:,0,None]
    x[:,:,3]=np.arange(t-1,-1,-1)/max(1,t-1)
    x[:,-1,4]=1
    x[:,:,5:7]=x[ids[v.goal.handle],:,:2]
    x[:,:,7]=2*v.goal.target-1
    x[ids[v.goal.handle],:,8]=1
    incidence=np.zeros((p,n),np.float32)
    actions=np.zeros((p,A),np.float32)
    for i,((op,args),cost) in enumerate(zip(v.legal,v.prices)):
        require(op<4 and len(args)<=1)
        if args:
            incidence[i,ids[args[0]]]=1
        actions[i,op]=1
        actions[i,-2:]=cost/1000,v.remaining/16
    return x,incidence,actions,np.arange(p)<k


def batch(views,pad=9):
    return tuple(map(np.stack,zip(*(encode(v,pad) for v in views))))
