"""Predict reusable dependencies through the outcome of fitting a different instance.

The conditional kernel never observes either hidden coefficient vector. It
is trained only on binary outcomes of new queries on a related instance.
"""
import torch
from torch import nn
from torch.nn import functional as F


def describe(inputs,estimates):
    m,x,roles=inputs
    # m and x are oriented toward observed wins. W uses the original
    # orientation. Preserve magnitude and reversals without sharing signs.
    b,n,d=x.shape
    a,w,z=[v for v,s in estimates]
    u=x/(1+x.square().mean(-1,keepdim=True).sqrt())
    c0=(u*torch.sigmoid(-m.unsqueeze(-1)/2)).sum(1)/n**.5
    m1=m+(x@z.unsqueeze(-1)).squeeze(-1)
    c1=(u*torch.sigmoid(-m1.unsqueeze(-1)/2)).sum(1)/n**.5
    columns=torch.stack([a.abs(),w.abs(),z.abs(),(a-z).abs(),(w-z).abs(),
              c0.abs(),c1.abs(),c0*z,c1*z,u.square().mean(1),u.abs().amax(1)],-1)
    return torch.cat([columns,roles],-1)


class Transport(nn.Module):
    """Predict a positive contribution for each potential prior feature."""
    def __init__(self,columns=12,width=32):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(columns,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.evaluate=nn.Sequential(nn.Linear(2*width,width),nn.SiLU(),nn.Linear(width,1))
        self.scale=nn.Parameter(torch.zeros(()))

    def forward(self,terms):
        h=self.encode(terms)
        pooled=h.mean(1,keepdim=True).expand_as(h)
        logw=self.evaluate(torch.cat([h,pooled],-1)).squeeze(-1)
        return .0001+F.softplus(logw-2.)

    def loss(self,terms,recipient):
        design,goals,nominal,sign=recipient
        w=self(terms)
        kernel=w[:,:,None]*design.transpose(1,2)
        system=design@kernel+torch.eye(design.size(1),dtype=w.dtype,device=w.device)
        # Every balanced input is oriented towards the measured winner.
        rhs=system.new_ones((*system.shape[:2],1))
        y=(kernel@torch.linalg.solve(system,rhs)).squeeze(-1)
        correction=(goals@y.unsqueeze(-1)).squeeze(-1)
        margin=nominal+correction*(.25+4*torch.sigmoid(self.scale))
        return F.softplus(-margin*sign/2).mean()
