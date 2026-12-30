"""Learn how to revise an executable additive program from binary comparisons.

A row is (signed initial margin, signed change for each admissible term).
The designation of a term never enters. Its construction cost and state
requirement can be visible. Downstream labels enter only the objective.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Revision(nn.Module):
    def __init__(self,descriptors=1,width=32,rounds=3):
        super().__init__()
        self.rounds=rounds
        self.initial=nn.Sequential(nn.Linear(descriptors,width),nn.Tanh())
        # A row sends messages about its unexplained margin, variability
        # and previous fitted value. Even channels condition both signs.
        self.send=nn.Sequential(nn.Linear(6,width),nn.SiLU(),nn.Linear(width,12))
        self.revise=nn.GRUCell(12,width)
        self.rank=nn.Linear(width,1)
        self.noise=nn.Sequential(nn.Linear(width,1),nn.Softplus())

    def forward(self,margin,changes,descriptors,rounds=None):
        b,n,k=changes.shape
        root=self.initial(descriptors)
        state=root[:,:,None,:].expand(-1,-1,2,-1).reshape(b*k*2,-1)
        base=margin
        norm=changes.square().mean(-1).sqrt()
        scale=1+norm
        dx=changes.transpose(1,2)/scale[:,None,:]
        even=dx.square()
        score=base
        weights=changes.new_zeros(b,k)
        out=[]
        for t in range(self.rounds if rounds is None else rounds):
            variance=(changes.square()@weights.square().unsqueeze(-1)).squeeze(-1)
            rows=torch.stack([score/scale,base/scale,(score-base)/scale,
                              norm,variance,torch.full_like(norm,n**-.5)],dim=-1)
            signal=self.send(rows)/math.sqrt(n)
            odd=dx@signal[:,:,:8]
            shared=even@signal[:,:,8:]
            # Mirror every candidate. Sign reversal interchanges its states.
            pos=torch.cat((odd,shared),-1)
            neg=torch.cat((-odd,shared),-1)
            update=torch.stack([pos,neg],dim=2).reshape(b*k*2,-1)
            state=self.revise(update,state)
            pair=state.reshape(b,k,2,-1)
            logits=self.rank(pair).squeeze(-1)
            weights=torch.tanh(logits[:,:,0]-logits[:,:,1])
            score=base+(changes@weights.unsqueeze(-1)).squeeze(-1)
            noise=.25+self.noise(pair.mean((1,2)))
            out.append((weights,noise))
        return out

    def loss(self,inputs,answers):
        """No edge labels. Future paid decisions supervise every refinement."""
        initial,x,sign=answers
        heads=self(*inputs)
        losses=[]
        for w,scale in heads:
            future=initial+(x@w.unsqueeze(-1)).squeeze(-1)
            losses.append(F.softplus(-future*sign/scale).mean())
        weights=torch.arange(1,len(losses)+1,device=initial.device)
        return torch.stack(losses)@weights.to(initial.dtype)/weights.sum()
