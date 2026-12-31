"""Prefix-only posterior occupancy under independent surrogate challenges."""
import numpy as np
import torch
from .network import FLOOR


def mass(x,obs,size,appeal):
    """For each word compute Pr(y) and Pr(L_t | y) before each challenge."""
    b,n,_ = x.shape
    index = np.arange(size)
    leader = (x[:,:,0,None]==index).astype(np.float64)
    track = []
    for t in range(8):
        c,previous = x[:,:,t+1,None],x[:,:,t,None]
        target = c==index
        # Equal operands share a comparison. Idle cannot displace anyone.
        admit = np.where((c==0)|target,0.,np.where(index==0,1.,.5))
        if appeal:
            extra = np.where((c==0)|target|(previous==index)|(c==previous),0.,
                             np.where(previous==0,1.,.5))
            admit += (1-admit)*extra
        chance = np.where(obs[:,:,t,None],1-FLOOR,FLOOR)
        yes,no = admit*chance,(1-admit)*(1-chance)
        track.append((leader,target,yes,no))
        leader = leader*no+target*(leader*yes).sum(-1,keepdims=True)
    evidence = leader.sum(-1)
    weights = np.empty((b,n,8,size))
    later = np.ones_like(leader)
    for t in reversed(range(8)):
        earlier,target,yes,no = track[t]
        later = no*later+yes*(target*later).sum(-1,keepdims=True)
        weights[:,:,t] = earlier*later/evidence[:,:,None]
    return weights,np.log(evidence).sum(1)


def block(x,y,size):
    b,n,_ = x.shape
    sign = (y[:,:2].sum((1,2))+1-2*y[:,1,0])>8
    obs = y^sign[:,None,None]
    left,a = mass(x,obs,size,False)
    right,d = mass(x,obs,size,True)
    q = np.exp(d-np.logaddexp(a,d))[:,None,None,None]
    weights = (1-q)*left+q*right
    before,c = x[:,:,:-1,None],x[:,:,1:,None]
    h = np.arange(size)
    distinct = h!=before
    slots = np.arange(b)[:,None,None,None]
    out = np.zeros((b,size,size,6),np.float64)
    observed = obs[:,:,:,None]
    np.add.at(out,(slots,c,h,observed+2*distinct),weights)
    np.add.at(out,(slots,c,before,observed+4),(weights*distinct).sum(-1,keepdims=True))
    return out.astype(np.float32)


def soft(x,y,size=25):
    x,y = np.asarray(x,dtype=np.int32),np.asarray(y,dtype=np.int32)
    b,n,k = x.shape
    if (k!=9 or y.shape!=(b,n,8) or not b or not 2<=n<=32 or
            x.min()<0 or x.max()>=size or y.min()<0 or y.max()>1):
        raise ValueError('prefix shape or alphabet')
    return torch.from_numpy(np.concatenate([block(x[i:i+64],y[i:i+64],size)
                                              for i in range(0,b,64)]))
