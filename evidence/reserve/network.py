"""Learned symmetric messages predicting costs of sharing capacity."""
import torch
from torch import nn

WIDTH = 32


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Linear(60,WIDTH)
        self.update = nn.Linear(3*WIDTH,WIDTH)
        self.pred = nn.Linear(WIDTH,1)

    def forward(self,x,depth=2):
        n = x.shape[1]
        mask = (1-torch.eye(n,dtype=x.dtype,device=x.device))[None,:,:,None]
        h = self.emb(x).tanh()*mask
        for _ in range(depth):
            feature = h.permute(0,3,1,2)
            product = (feature@feature).permute(0,2,3,1)/(n-2)**.5
            before = h.mean(2)
            z = torch.cat([h,before[:,None]+before[:,:,None],product],-1)
            h = (h+self.update(z).tanh())*mask
        return self.pred(h).squeeze(-1)


def outputs(net,row,depth):
    x,p,target = row
    scores = net(x,depth)
    chosen = scores[torch.arange(len(p))[:,None],p[:,:,0],p[:,:,1]]
    return chosen,target


def loss(net,row,depth):
    logit,replies = outputs(net,row,depth)
    return nn.functional.binary_cross_entropy_with_logits(logit,replies)
