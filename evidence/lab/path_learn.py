"""Learn a positive inverse update and a regime mixture from later predictions only."""
import numpy as np
import torch
from torch import nn

from .path_memory import STATIC
from .path_baseline import fit_sparse,vector

SPLIT=468


class Inverse(nn.Module):
    def __init__(self,width=128,rounds=2,flat=False):
        super().__init__()
        self.width=width
        self.rounds=rounds
        self.flat=flat
        self.event=nn.Sequential(nn.Linear(9,width),nn.Tanh())
        if flat:
            self.encoder=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width),
                nn.SiLU(),nn.Linear(width,width))
        else:
            self.encoder=nn.GRU(width,width,batch_first=True)
        self.local=nn.Sequential(nn.Linear(8,16),nn.SiLU(),nn.Linear(16,1))
        self.summary=nn.Linear(width,4)
        self.mix=nn.Sequential(nn.Linear(width+6,32),nn.SiLU(),nn.Linear(32,1))

    @staticmethod
    def events(x,y):
        def describe(a):
            mu=a.mean(-1)
            v=a.var(-1,unbiased=False)
            return mu,v,(mu-y).abs(),(y-mu)**2
        return torch.stack([y,*describe(x[:,:,:SPLIT]),*describe(x[:,:,SPLIT:])],-1)

    def update(self,x,y,token):
        b,n,d=x.shape
        p=torch.full((b,d),1/d,dtype=x.dtype,device=x.device)
        past=torch.zeros_like(p)
        eye=torch.eye(n,dtype=x.dtype,device=x.device)
        signal,shift,scale,ridge=token.unbind(-1)
        noise=.0005+.03*torch.sigmoid(ridge)
        support=x.mean(1)
        for j in range(self.rounds):
            mu=(x@p.unsqueeze(-1)).squeeze(-1)
            z=x-mu[:,:,None]
            kernel=(z*p[:,None,:])@z.transpose(1,2)+noise[:,None,None]*eye
            rhs=(y-mu).unsqueeze(-1)
            solution=torch.linalg.solve(kernel,rhs)
            delta=(z.transpose(1,2)@solution).squeeze(-1)
            feat=torch.stack([delta,delta.abs(),past,torch.log(p*d+1e-6),
                    support,(z*y[:,:,None]).mean(1),signal[:,None]+0*p,scale[:,None]+0*p],-1)
            correction=self.local(feat).squeeze(-1)
            raw=1+delta+correction+shift[:,None]
            positive=nn.functional.softplus(raw*2.)+.003
            p=p*positive
            p=p/p.sum(-1,keepdim=True)
            p=.99*p+.01/d
            past=delta
        dy=y-(x@p.unsqueeze(-1)).squeeze(-1)
        return p,torch.stack([dy.abs().mean(1)*10,dy.square().mean(1)*100,
                 (rhs*solution).mean((1,2))],-1)

    def forward(self,x,y):
        events=self.event(self.events(x,y))
        state=self.encoder(events.mean(1)) if self.flat else self.encoder(events)[1][-1]
        token=self.summary(state)
        a,sa=self.update(x[:,:,:SPLIT],y,token)
        b,sb=self.update(x[:,:,SPLIT:],y,token)
        gate=torch.sigmoid(self.mix(torch.cat((state,sa,sb),-1)))
        return torch.cat([gate*a,(1-gate)*b],1)

    @torch.no_grad()
    def infer(self,x,y):
        a=torch.tensor(x[None,:,:STATIC],dtype=torch.float32)
        t=torch.tensor(y[None],dtype=torch.float32)
        p=self(a,t)[0].double().numpy()
        return np.r_[p/p.sum(),0.]


def distill(x,y,p,design,penalty=4.):
    # Match the predicted response on a common, unlabelled reference set.
    # Give measured readings greater leverage than any individual prediction.
    target=np.r_[penalty*y,design@p]
    library=np.vstack([penalty*x,design])
    return fit_sparse(library,target,scale=True,reg=.00001)


def uncertainty(x,p,menu,reference):
    # Linearized reduction in integrated predictive variance under the inferred masses.
    # Rank queries only, never use simulated replies as paid data.
    a=x-x@p[:,None]
    b=menu-menu@p[:,None]
    z=reference-reference@p[:,None]
    kernel=(a*p)@a.T+.01*np.eye(len(a))
    conditional=b-np.linalg.solve(kernel,(a*p)@b.T).T@a
    weighted=conditional*p
    cross=weighted@z.T
    return np.mean(cross**2,axis=1)/(.01+(weighted*b).sum(1))
