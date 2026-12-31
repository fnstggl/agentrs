"""Slot-equivariant forecasts of investigation and shared-bill value."""
import numpy as np
import torch
from torch import nn
from . import network
from .records import require


class Choice(nn.Module):
    def __init__(self):
        super().__init__()
        self.process=nn.Sequential(nn.Linear(15,24),nn.SiLU(),nn.Linear(24,16),
                                   nn.SiLU(),nn.Linear(16,2),nn.Tanh())
    def forward(self,x):
        return self.process(x)


@torch.no_grad()
def evidence(net,n,x,y,anchor):
    z,_=net(n,network.incidence(n,x,y))
    return z.numpy()[np.arange(len(x)),anchor]


def packet(scores,withheld):
    x=scores.copy()
    x[:,0]=2
    member=(-x).argsort(1,kind='stable').argsort(1)<x.shape[1]//4
    member[withheld]=False
    return member


def inputs(scores,x,y,mask,blind=False):
    n=scores.shape[1]
    k=x[:,3:11,1]//4
    b=np.arange(len(x))[:,None]
    tested=np.zeros_like(mask)
    tested[b,k]=True
    response=np.zeros_like(scores)
    q=abs(y[:,3:11])
    response[b,k]=(q==4).astype(int)-(q==8).astype(int)
    positive=response>0
    negative=response<0
    cols=[tested,mask,mask.any(1)[:,None],mask&tested,scores,abs(scores),
          positive,negative,response*(2*mask.astype(int)-1)]
    for use in (mask,~mask):
        cols.extend([(use&v).sum(1,keepdims=True)/4 for v in (positive,negative,tested)])
    h=np.stack(np.broadcast_arrays(*cols),axis=2).astype('f')
    if blind:
        h[:,:,4:]=0
    require(h.shape==(len(x),n,15),'features')
    return torch.from_numpy(h)
