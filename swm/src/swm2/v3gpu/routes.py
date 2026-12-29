"""Induce separate executable feature graphs for different regions.

A generated graph can rewire a branch onto a subset of the actual input
columns. A learned weight function scores arbitrary candidate nodes by
support-set fit. Only the selected structure leaves the investigator.
"""
from dataclasses import dataclass
import torch
from torch import nn
from . import solve as SO, plastic as P


@dataclass
class Routed:
    original: torch.Tensor
    edited: torch.Tensor
    composed: torch.Tensor
    slots: torch.Tensor
    # [batch, 2] indices select the inside and outside branches.
    index: torch.Tensor
    # Ordered raw features learned from recipient observations.
    order: torch.Tensor
    widths: tuple

    def program(self,j):
        return P.Program(self.original,(self.original,self.edited,self.composed,self.original,self.original)[j],
                         self.slots,torch.full_like(self.index[:,0],j))


def solve_many(k,q,y,on,classes):
    n,t,m,d=k.shape
    many=lambda v:v.repeat_interleave(t,0)
    K,Q,Y,O,C=k.flatten(0,1),q.flatten(0,1),many(y),many(on),many(classes)
    def run(i):
        return SO.solve(K[i],Q[i],Y[i],O[i],C[i])[:2]
    return [torch.cat(v).unflatten(0,(n,t)) for v in zip(*(run(i) for i in torch.arange(n*t,device=k.device).split(64)))]


def evidence(own,y,mask,cls):
    # Support-only jackknife predictions. SO.solve shares normalization
    # and calibrated kernel weights across rows, so these scores are
    # diagnostic features and never used as final evaluation labels.
    ll=own.gather(-1,y[:,None,:,None].expand(-1,own.size(1),-1,1)).squeeze(-1)
    prior=cls.sum(-1).float().log()[:,None,None]
    m=mask[:,None,:]
    n=m.float().sum(2).clamp_min(1)
    mean=lambda v:(v*m).sum(2)/n
    p=own.exp()
    return torch.stack([mean(ll+prior),mean(ll.clamp_min(-2)+prior),
                        mean(ll.exp()),mean((p*own).sum(-1)+prior),
                        mean((own.argmax(-1)==y[:,None]).float()),
                        mean((ll+prior).square()).sqrt()],2)


def induce(s,graphs):
    b=s.b
    on=s.on & P.outside(b,s.x)
    x,y=s.x,s.y
    # Candidate generation is confined to paid rows. Unused coordinates
    # score below all varying coordinates. No role or target metadata.
    candidate=x.transpose(1,2)[...,None]
    ok=on.sum(1)>=3
    seen=torch.where(ok[:,None],on,s.on)
    own,_=solve_many(candidate,candidate[:,:,:1],y,seen,b.classes)
    score=evidence(own,y,seen,b.classes)[:,:,0]
    valid=(x.abs()*seen[...,None]).sum(1)>0
    order=score.masked_fill(~valid,-1e5).argsort(1,descending=True)
    return Routed(graphs[0].original,graphs[1].replacement,graphs[2].replacement,b.slots,
                  torch.zeros(b.B,2,dtype=torch.long,device=b.dev),order,(1,2,4,8))


def candidates(graph,b,x,y,on,q):
    # Common representation, edited representation, posterior combination,
    # split readouts, all raw, then four new input subsets on the outside.
    # Single readout estimates have access to labels from both regions.
    side=P.outside(b,x)
    masks=(on & ~side,on & side)
    xs,qs=[],[]
    pad=lambda z:torch.nn.functional.pad(z,(0,x.size(-1)-z.size(-1)))
    for j in range(3):
        prog=graph.program(j)
        xs.append(pad(prog.project(b,x)))
        qs.append(pad(prog.project(b,q)))
    own,pred=solve_many(torch.stack([*xs,x],1),torch.stack([*qs,q],1),y,on,b.classes)
    raw=lambda t,n:t.gather(2,graph.order[:,None,:n].expand(-1,t.size(1),-1))
    branches=[]
    for a,w in enumerate(masks):
        mask=torch.where(w.any(1)[:,None],w,on)
        feats=evidence(own,y,w,b.classes)
        if a==1:
            X=[xs[0]]+[pad(raw(x,d)) for d in graph.widths]
            Q=[qs[0]]+[pad(raw(q,d)) for d in graph.widths]
        else:
            X,Q=[xs[0]],[qs[0]]
        cv,p=solve_many(torch.stack(X,1),torch.stack(Q,1),y,mask,b.classes)
        e=evidence(cv,y,w,b.classes)
        t=torch.cat([feats,e],1)
        stat=torch.cat((evidence(own,y,on,b.classes),
                        evidence(cv,y,mask,b.classes)),1)
        types=torch.tensor([0,1,1,2,3]+[4]*(len(X)-1),device=x.device)
        tag=torch.nn.functional.one_hot(types,5).float()[None].expand(len(x),-1,-1)
        info=torch.stack([w.sum(1)/32,b.k.float()/4,torch.full_like(b.k,a)],1)
        f=torch.cat([t,stat,tag,info[:,None].expand(-1,t.size(1),-1)],2)
        branches.append((f,torch.cat((pred,p),1)))
    return branches


def deploy(art,env,judge=None):
    # No stored readouts, training data, or evaluator state. Group by the
    # exported branch, fit only the chosen nodes, then dispatch by region.
    b,x,y,on=env.inputs,env._x,env._y,env._on
    q=b.asked
    def make(z,j):
        out=z.clone()
        for k in range(3):
            pick=(j==k) | ((j==4)&(k==0))
            if pick.any():
                t=art.program(k).project(b,z)
                out[pick]=torch.nn.functional.pad(t[pick],(0,z.size(-1)-2))
        for k,width in enumerate(art.widths,5):
            pick=j==k
            if pick.any():
                z0=z[pick].gather(2,art.order[pick,None,:width].expand(-1,z.size(1),-1))
                out[pick]=torch.nn.functional.pad(z0,(0,z.size(-1)-width))
        return out
    side=P.outside(b,x)
    vals=[]
    for a,mask in enumerate([on & ~side,on & side]):
        j=art.index[:,a]
        m=torch.where(((j>=4)&mask.any(1))[:,None],mask,on)
        vals.append(SO.solve(make(x,j),make(q,j),y,m,b.classes)[1])
    p=torch.where(P.outside(b,q)[...,None],vals[1],vals[0])
    return p if judge is None else -p.clamp_min(-9.21034).gather(2,judge[...,None]).squeeze(2)


class Ranker(nn.Module):
    """Shared set function gives every candidate its own expected gain."""
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(20,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.out=nn.Sequential(nn.Linear(96,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,x):
        h=self.local(x)
        return self.out(torch.cat((h,h.amax(1,keepdim=True).expand_as(h),
                                      h.mean(1,keepdim=True).expand_as(h)),2)).squeeze(-1)

    def finish(self,s,graphs):
        art=induce(s,graphs)
        parts=candidates(art,s.b,s.x,s.y,s.on,s.x[:,:1])
        art.index=torch.stack([self(z).argmax(1) for z,_ in parts],1)
        return art
