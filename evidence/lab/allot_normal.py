"""A recurrent message per possible comparison with shared proposal weights."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as f

WIDTH = 16


class Normal(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(9,WIDTH)
        self.update = nn.Linear(WIDTH,1)
        self.temperature = nn.Parameter(torch.tensor(.5))
        self.strength = nn.Parameter(torch.tensor(.5))
        self.register_buffer('masks',torch.tensor(
            [[(p>>j)&1 for j in (2,1,0)] for p in range(8)],dtype=torch.float32))

    def forward(self,z,prob,steps=4,analytic=False):
        # z is B by P by three comparisons by 16 shared attributes.
        batch,num,width,dim = z.shape
        v = z.new_zeros((batch,dim))
        h = z.new_zeros((batch*num*width,WIDTH))
        base = 2*(prob@self.masks)-1
        belief = prob.clamp(min=1e-20).log()
        path = []
        for time in range(steps):
            proj = torch.einsum('bpcd,bd->bpc',z,v)
            tmp = 1.8*proj
            mass = torch.softmax(belief+tmp@self.masks.T,dim=2)
            implied = 2*(mass@self.masks)-1
            stated = torch.tanh(.5*tmp)
            residual = implied-stated
            if analytic:
                weight = base
            else:
                e = torch.stack([base,base.abs(),proj,stated,implied,residual,
                                residual.abs(),base*proj,torch.full_like(proj,time/3)],dim=3)
                h = self.cell(e.reshape(-1,9),h)
                weight = residual+self.update(h).reshape_as(proj)
            direction = torch.einsum('bpcd,bpc->bd',z,weight)/(num*width)**.5
            v = f.normalize(direction+self.strength*2*v,dim=-1,eps=1e-6)
            path.append(v)
        return torch.stack(path,dim=0)


def forecasts(net,z,p,q,steps=4,analytic=False):
    v = net(z,p,steps,analytic)
    return torch.einsum('sbd,bqd->sbq',v,q)*net.temperature.exp().clamp(.1,10.)


def integer(v):
    w = np.asarray(v,float)
    return np.rint(w*60/max(np.max(abs(w)),1e-8)).astype(int).reshape(2,8).tolist()
