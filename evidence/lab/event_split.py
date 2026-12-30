"""Induce a small register from the predicted consequences of merging events."""
import torch
from torch import nn
from torch.nn import functional as F


class EventSplit(nn.Module):
    def __init__(self,width=24,codes=8,rounds=2):
        super().__init__()
        self.rounds=rounds
        self.seed=nn.Sequential(nn.Linear(6,width),nn.SiLU(),nn.Linear(width,width),nn.Tanh())
        self.send=nn.Linear(width,8)
        self.step=nn.GRUCell(16,width)
        self.place=nn.Linear(width,codes)
        self.read=nn.Linear(width,codes-1)

    def forward(self,base,lag,tau=1.,hard=True):
        # lag[i,j] is the expected loss of the current increment at j
        # when preceded by i. It is a prediction from the bank only.
        b,s=base.shape
        diag=lag.diagonal(dim1=1,dim2=2)
        avg=lag.mean(2)
        features=torch.stack([base,diag,base*(1-base),avg,
                            lag.square().mean(2),avg.mean(1,keepdim=True).expand(-1,s)],-1)
        h=self.seed(features)
        for _ in range(self.rounds):
            msg=self.send(h)
            links=lag@msg/s
            residual=links-avg.unsqueeze(2)*msg.mean(1,keepdim=True)
            inbox=torch.cat([links,residual],dim=-1)
            h=self.step(inbox.flatten(0,1),h.flatten(0,1)).reshape(b,s,-1)
        logits=self.place(h)
        probs=(logits/tau).softmax(-1)
        if hard:
            choice=F.one_hot(probs.argmax(-1),probs.shape[-1]).to(probs.dtype)
            addr=choice+(probs-probs.detach())
        else:
            addr=probs
        # Code zero is the immutable reset. Only previous events can
        # suppress a static term. One column per available new state.
        ratios=self.read(h).sigmoid()
        values=base[:,:,None]*torch.cat([torch.ones_like(base[:,:,None]),ratios],-1)
        return addr,values,probs

    def predict(self,base,lag,words,tau=1.,hard=True):
        addr,values,probs=self(base,lag,tau,hard)
        increments=addr@values.transpose(1,2)
        # Final row represents the reset state. Last symbol blanks.
        field=F.pad(torch.cat([increments,base.unsqueeze(1)],dim=1),(0,1))
        before=F.pad(words[:,:,:-1],(1,0),value=base.shape[1])
        ids=before*(base.shape[1]+1)+words
        out=torch.gather(field.flatten(1),1,ids.flatten(1))
        return out.reshape(words.shape).sum(-1),probs

    def loss(self,base,lag,words,targets,tau=1.,hard=True,pairs=12):
        forecasts,probs=self.predict(base,lag,words,tau,hard)
        error=forecasts-targets
        contrasts=error[:,pairs:2*pairs]-error[:,:pairs]
        single=error[:,:2*pairs].square().mean()
        future=error[:,2*pairs:].square().mean()/32
        cost=1-probs[:,:,0].mean()
        return future+.5*single+contrasts.square().mean()+.001*cost
