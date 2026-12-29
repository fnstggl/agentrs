"""An executable conditional instruction with unknown gate and branches.

Training receives only many (X,Y) tasks. All proposals are compared on
separate future observations after inferring wiring on the task prefix.
"""
from dataclasses import dataclass

import torch

from . import assembly as A


@dataclass(frozen=True)
class Piece:
    weights: torch.Tensor   # [starts,9], affine gate and two affine leaves
    sharp: float

    def take(self,idx):
        return Piece(self.weights[idx].reshape(-1,9),self.sharp)

    def apply(self,a,b):
        w=self.weights.reshape(len(self.weights),9,*([1]*(a.ndim-1)))
        side=torch.sigmoid((w[:,0]+w[:,1]*a+w[:,2]*b)*self.sharp)
        u=w[:,3]+w[:,4]*a+w[:,5]*b
        v=w[:,6]+w[:,7]*a+w[:,8]*b
        return side*u.tanh()+(1-side)*v.tanh()


def adjust(w,X,Y,steps,seed,depth,lr,anneal):
    w=w.detach().clone().requires_grad_()
    opt=torch.optim.Adam([w],lr=lr)
    sample=torch.Generator().manual_seed(seed)
    for t in range(steps):
        p=t/steps
        net=Piece(w,3*anneal**p)
        i=torch.randint(len(X),(4,),generator=sample)
        L=A.profile(net,X[i],Y[i],depth)
        temp=.02*(.1**p)
        obj=(-temp*torch.logsumexp(-L/temp,dim=2)).mean(1).sum()
        opt.param_groups[0]['lr']=lr*(1-.9*p)
        opt.zero_grad()
        obj.backward()
        opt.step()
    return w.detach()


def candidates(X,Y,seed,starts=12,steps=180):
    w=torch.randn((starts,9),generator=torch.Generator().manual_seed(seed))*.7
    v=adjust(w,X,Y,steps,seed+1,2,.055,3)
    # Output signs and argument permutations are observationally equivalent
    # before composition. Give them independent chances to participate.
    w=torch.cat([v,v[:,[0,2,1,3,5,4,6,8,7]]])
    rev=w.clone()
    rev[:,3:]*=-1
    bank=Piece(torch.cat([w,rev]),10.)
    score=A.profile(bank,X,Y,3).amin(-1).mean(1)
    best=score.argsort()[:6]
    out=adjust(bank.weights[best],X,Y,steps,seed+2,3,.04,24)
    return Piece(out,72.)


def predictive(bank,X,Y,n=24):
    z=torch.cat([A.execute(bank,X,A.graphs(X.shape[2],k)) for k in (2,3)],2)
    loss,a,b=A.fit(z[...,:n],Y[None,:,None,:n],.03)
    j=loss.argmin(2)[:,:,None,None]
    pred=(a*z[...,n:]+b).gather(2,j.expand(-1,-1,-1,X.shape[1]-n))[:,:,0]
    return (pred-Y[None,:,n:]).square().mean((1,2))


@dataclass(frozen=True)
class Library:
    parts: tuple

    def take(self,i):
        return self.parts[int(i)]

    def evaluate(self,X,g):
        return torch.cat([A.execute(p,X,g) for p in self.parts],0)
