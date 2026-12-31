"""Estimate the value of retaining inputs under alternative delayed updates."""
import torch
from torch import nn
from .graph import check
from .link_credit import Joint,features


class Select(nn.Module):
    def __init__(self,mode):
        super().__init__()
        check(mode in ('live','individual','blind','shuffled','predictive'))
        self.mode = mode
        self.edges = Joint('live' if mode=='predictive' else mode)
        self.temporal = nn.Sequential(nn.Linear(14,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,x):
        links = self.edges(x)[0]
        if self.mode=='blind':
            x = x*x.new_tensor([0,1,0,0,0,0,0]*2)
        logits = self.temporal(x).squeeze(-1).sum(1)
        if self.mode!='individual':
            logits = logits+logits.mean(1,keepdim=True)
        return links,logits


def initialize(mode='live'):
    torch.manual_seed(17296350)
    torch.use_deterministic_algorithms(True)
    return Select(mode)


def policy(e,t,idx):
    b = torch.arange(len(e))[:,None]
    u,v,r = idx.unbind(-1)
    a,c,d = e[b,u,r].sigmoid(),e[b,v,r].sigmoid(),t[b,r].sigmoid()
    single = torch.stack([1-a,torch.zeros_like(a),torch.zeros_like(a),a],dim=-1)
    both = torch.stack([(1-a)*(1-c),(1-a)*c,a*(1-c),a*c],dim=-1)
    mass = torch.where((u==v).unsqueeze(-1),single,both)
    return torch.cat([mass*(1-d[...,None]),mass*d[...,None]],dim=-1)


def loss(net,x,idx,reward):
    p = (policy(*net(x),idx)*reward).sum(-1)
    nll = -p.clamp(min=1.e-6).log().mean()
    return nll if net.mode=='predictive' else 1-p.mean()+.15*nll


@torch.no_grad()
def scores(net,x,y):
    logits,updates = net(torch.from_numpy(features(x,y))[None])
    check(torch.isfinite(logits).all() and torch.isfinite(updates).all())
    return logits[0].numpy(),updates[0].numpy()
