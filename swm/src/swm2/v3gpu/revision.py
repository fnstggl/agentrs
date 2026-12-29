"""Residual update with a frozen prior. Share the GRU across all competing
graphs. Each update can change mixture weights and calibration. At eight
rows its output must exactly equal the starting predictor.
"""
import torch
from torch import nn
from . import integrate as IM, routes as RT


class Update(nn.Module):
    def __init__(self,recurrent=True):
        super().__init__()
        self.recurrent=recurrent
        self.cell=nn.GRU(40,32,batch_first=True)
        self.out=nn.Sequential(nn.Linear(96,32),nn.SiLU(),nn.Linear(32,2))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self,x):
        # [recipients, prefix, candidates, diagnostics]. Only current and
        # preceding summaries are visible. Same input width in the control.
        b,t,k,d=x.shape
        if self.recurrent:
            delta=torch.cat([torch.zeros_like(x[:,:1]),x[:,1:]-x[:,:-1]],1)
            a=torch.cat([x,delta],3).transpose(1,2).reshape(b*k,t,-1)
        else:
            a=torch.cat([x,x],3).transpose(1,2).reshape(b*k*t,1,-1)
        h=self.cell(a)[0].reshape(b,k,t,-1).transpose(1,2)
        q=self.out(torch.cat([h,h.mean(2,keepdim=True).expand_as(h),
                               h.amax(2,keepdim=True).expand_as(h)],3))
        return torch.cat([torch.zeros_like(q[:,:1]),q[:,1:]],1)


def revise(params,delta):
    w,t=params
    p=(w+delta[...,0]).log_softmax(-1)
    # Preserve the prior bit for bit with no correction.
    p=torch.where((delta[...,0]==0).all(-1,keepdim=True),w,p)
    return p,(t*torch.exp(.65*torch.tanh(delta[...,1]))).clamp(.1,5)


class Builder:
    """Used with a shared fixed schedule. Build a new instance per episode."""
    def __init__(self,base,update):
        self.base,self.update=base,update
        self.records={}

    def record(self,s,graphs):
        t=len(s.events)
        if t not in (0,1,3,6):
            return
        if t==0:
            self.records.clear()
        graph=RT.induce(s,graphs)
        parts=RT.candidates(graph,s.b,s.x,s.y,s.on,s.x[:,:1])
        self.records[t]=[x for x,_ in parts]

    def finish(self,s,graphs):
        if not (s.count.sum(1)==len(s.events)).all():
            raise ValueError('fixed prefix required for the matched-start study')
        dist=self.base.finish(s,graphs)
        t=len(s.events)
        if t not in self.records:
            raise ValueError('use a 0, 1, 3 or 6 lot schedule')
        for a in range(2):
            x=torch.stack([z[a] for z in self.records.values()],1)
            dist.params[a]=revise(dist.params[a],self.update(x)[:,-1])
        return dist
