"""Estimate individual and delayed changes in prediction loss before choosing a probe."""
import torch
from torch import nn


def emitted(writer,total,count):
    s = total/count.clamp_min(1).sqrt()[...,None,None]
    return writer(s.reshape(-1,79,2)).reshape(*s.shape[:-2],79)


def changes(x):
    return torch.stack([x,x],-1),torch.stack([x,-x],-1)


def probability(z):
    return .0625+.875*z.sigmoid()


def describe(writer,total,count,x):
    # total is the unnormalized two-column evidence sum.
    base = emitted(writer,total,count)[:,None,:].expand_as(x)
    yes,no = changes(x)
    after = [emitted(writer,total[:,None]+v,count[:,None]+1) for v in (yes,no)]
    p = probability((x*base).sum(-1))
    cols = [x[:,:,1:13].mean(-1),p,p*(1-p),
            (count[:,None]/30).expand_as(p)]
    for v in (base,*after,after[0]-after[1]):
        cols.append(v[:,:,0])
        for part in (slice(1,13),slice(13,None)):
            z = v[:,:,part]
            cols += [(z*x[:,:,part]).sum(-1),z.sum(-1),z.square().sum(-1).sqrt(),
                     z.abs().amax(-1)]
    for v in after:
        delta = v-base
        cols += [delta.square().sum(-1),(delta*base).sum(-1)]
    return torch.stack(cols,-1),p,base,after


class Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(44,48),nn.SiLU(),nn.Linear(48,32),
                                 nn.SiLU(),nn.Linear(32,1))

    def forward(self,v):
        return self.mlp(v).squeeze(-1)


@torch.no_grad()
def credit(writer,x,y,k):
    kx = x[:,k:k+10]
    kv = y[:,k:k+10]
    total = torch.stack([x[:,:k].sum(1),((2*y[:,:k,None]-1)*x[:,:k]).sum(1)],-1)
    count = torch.full((len(x),),float(k))
    v,p,base,answers = describe(writer,total,count,kx)
    z = x[:,-8:]
    def loss(weights):
        forecast = probability(weights.bmm(z.transpose(1,2)))
        return (forecast-y[:,None,-8:]).square().mean(-1)
    updated = torch.where(kv[:,:,None].bool(),*answers)
    cost = loss(updated)
    single = loss(base)-cost
    increment = torch.stack([kx,kx*(2*kv[:,:,None]-1)],-1)
    delayed = 0.
    for q in (1,5):
        after = total[:,None]+increment+torch.roll(increment,q,1)
        later = emitted(writer,after,count[:,None]+2)
        delayed = delayed+(torch.roll(cost,q,1)-loss(later))*.5
    return v,torch.stack([single,delayed],-1),p,kv
