"""Bind a public stream to the general margin revision mechanism."""
import numpy as np
from .features import SITES,matrix

DESCRIPTORS=SITES[:,2:3].astype(np.float32)


def context(actions,chosen):
    b,n,_,d=actions.shape
    base,x=matrix(actions.reshape(-1,2,d))
    sign=2*(chosen^chosen[:,0:1]^1)-1
    initial=base.reshape(b,n).astype(np.float32)+.5
    phi=x.reshape(b,n,-1).astype(np.float32)
    return initial*sign,phi*sign[:,:,None],np.repeat(DESCRIPTORS[None],b,0)


def targets(goals,wins,first):
    b,n,_,d=goals.shape
    base,x=matrix(goals.reshape(-1,2,d))
    return (base.reshape(b,n).astype(np.float32)+.5,x.reshape(b,n,-1).astype(np.float32),
            (2*(wins^first[:,None]^1)-1).astype(np.float32))


def from_rows(rows):
    a,b,y=zip(*rows)
    return context(np.array([[*zip(a,b)]],np.int16),np.asarray([y],np.int8))
