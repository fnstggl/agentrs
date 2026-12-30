"""Goal-weighted probe advantage and intervention scoring on a shared public path."""
import numpy as np
import torch
from torch import nn


class Buyer(nn.Module):
    def __init__(self, width=128, recurrent=True, iterations=1):
        super().__init__()
        self.recurrent = recurrent
        self.iterations = iterations
        self.event = nn.Sequential(nn.Linear(9,width),nn.Tanh())
        self.memory = nn.GRU(width,width,batch_first=True) if recurrent else nn.Sequential(
            nn.Linear(width,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,width))
        self.item = nn.Sequential(nn.Linear(14,width),nn.Tanh())
        self.slot = nn.Sequential(nn.Linear(68,width),nn.Tanh())
        self.reason = nn.GRUCell(width,width)
        self.action = nn.Sequential(nn.Linear(width*2,64),nn.SiLU(),nn.Linear(64,2))
        self.retain = nn.Sequential(nn.Linear(width*2,64),nn.SiLU(),nn.Linear(64,1))
        self.register_buffer('blind', torch.zeros(24,64))

    def forward(self,seq,features,stats,n,valid):
        x = self.event(seq)
        if self.recurrent:
            memory = self.memory(x)[0][torch.arange(len(x)),n-1]
        else:
            known = torch.arange(x.shape[1])[None,:] < n[:,None]
            memory = self.memory((x*known[...,None]).sum(1)/n[:,None])
        items = self.item(features)
        slots = self.slot(stats)
        for _ in range(self.iterations):
            logits = (slots*memory[:,None]).sum(-1)/memory.shape[-1]**.5
            prob = logits.masked_fill(~valid,-torch.inf).softmax(1)
            memory = self.reason((prob[...,None]*slots).sum(1),memory)
        def inputs(t):
            return torch.cat((memory[:,None].expand_as(t),t),dim=2)
        return self.action(inputs(items)),self.retain(inputs(slots)).squeeze(-1)

    @torch.no_grad()
    def infer(self,seq,features,stats,policy):
        q,r = self(*[torch.from_numpy(a[None]) for a in (seq,features,stats)],
                   torch.tensor([len(seq)]),torch.ones((1,len(stats)),dtype=torch.bool))
        return q[0,:,int(policy!='one')].numpy()/10, r[0].numpy()/10
