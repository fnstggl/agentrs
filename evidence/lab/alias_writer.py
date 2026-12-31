"""Learned flag and pair contributions. Public support moments in, program terms out."""
from itertools import combinations
from torch import nn
import torch

PAIRS = list(combinations(range(12),2))
EDGE = torch.tensor([[float(i in p) for p in PAIRS] for i in range(12)])
LEFT,RIGHT = torch.tensor(PAIRS).T.contiguous()


def features(x):
    # Products of centered binary inputs use good numerical scale.
    flags = (2*((x[...,None]>>torch.arange(12))&1)-1).float()
    return torch.cat([torch.ones_like(flags[...,:1]),flags,
                      flags[...,LEFT]*flags[...,RIGHT]],dim=-1)


def history(x,y,w):
    # x is a design matrix of Boolean characters. y in [-1,1].
    count = w.sum(-1,keepdim=True)
    sums = torch.stack([w,w*y],1).bmm(x)
    return sums.transpose(1,2)/count.clamp_min(1).sqrt().unsqueeze(2)


def block(n,h):
    return nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())


class Writer(nn.Module):
    def __init__(self,width=24):
        super().__init__()
        self.pair = block(8,width)
        self.node = block(4+width,width)
        self.center = block(2+width*2,width)
        self.cross = block(3*width,width)
        self.single = block(2*width,width)
        self.edge_out = nn.Linear(width,1)
        self.node_out = nn.Linear(width,1)
        self.offset = nn.Linear(width,1)

    def forward(self,s):
        g,n,e = s[:,:1],s[:,1:13],s[:,13:]
        # Both positive and negative evidence and both endpoints matter.
        a,b = n[:,LEFT],n[:,RIGHT]
        p = self.pair(torch.cat([e,a+b,(a-b).abs(),g.expand(-1,66,-1)],-1))
        support = torch.matmul(EDGE,p)/11
        v = self.node(torch.cat([n,g.expand(-1,12,-1),support],-1))
        r = self.center(torch.cat([g,p.mean(1,True),v.mean(1,True)],-1))
        p = self.cross(torch.cat([p,torch.matmul(EDGE.T,v),r.expand(-1,66,-1)],-1))
        v = self.single(torch.cat([v,r.expand(-1,12,-1)],-1))
        raw = torch.cat([self.offset(r),self.node_out(v),self.edge_out(p)],1).squeeze(-1)
        return (2.5*torch.tanh(raw/2.5))


def quantize(weights):
    return (32*weights).round().long()
