"""An exchangeable scorer of executable unary and binary reductions."""
from functools import lru_cache
import torch
from torch import nn
import torch.nn.functional as F
from .rollup import BINARY, UNARY, check


@lru_cache(8)
def schema(s):
    a = [(0,j,j) for j in range(s)]
    for f in range(1,6):
        a.extend((f,j,j) for j in range(s))
    for op,name in enumerate(BINARY,6):
        a.extend((op,i,j) for i in range(s) for j in range(s) if name=='sub' or i<=j)
    op,l,r = torch.tensor(a,dtype=torch.long).T.contiguous()
    roles = (F.one_hot(l,s) | F.one_hot(r,s)).float()
    return op,l,r,roles


def expressions(raw):
    """raw is [batch,channels,partitions,ticks]. Enumerate legal single operations."""
    s = raw.shape[1]
    op,l,r,_ = schema(s)
    prev = F.pad(raw[...,:-1],(1,0))
    older = F.pad(raw[...,:-2],(2,0))
    sums = raw+prev+older
    p = prev.clone()
    p[...,0] = raw[...,0]
    older[...,:2] = raw[...,:2]
    lo = torch.minimum(raw,torch.minimum(p,older))
    hi = torch.maximum(raw,torch.maximum(p,older))
    parts = [raw,prev,raw-prev,sums,lo,hi]
    for k,fn in enumerate((torch.add,torch.sub,torch.minimum,torch.maximum),6):
        mask = op==k
        parts.append(fn(raw[:,l[mask]],raw[:,r[mask]]))
    return torch.cat(parts,1)


def summaries(a,y):
    y = y[:,None]
    def avg(z):
        return z.mean(dim=(-2,-1))
    def cos(u,v):
        return avg(u*v)/torch.sqrt((avg(u*u)+1.e-5)*(avg(v*v)+1.e-5))
    aa,bb = a.abs(),y.abs()
    match = torch.maximum(avg((a==y).float()),avg((a==-y).float()))
    distance = torch.minimum(avg((a-y).abs()),avg((a+y).abs()))
    scale = 1+avg(aa)+avg(bb)
    da,dy = a.diff(dim=-1),y.diff(dim=-1)
    ca = a-avg(a)[...,None,None]
    cy = y-avg(y)[...,None,None]
    z = [cos(a,y).abs(),cos(ca,cy).abs(),cos(aa,bb),cos(da,dy).abs(),
         cos(a[...,:-1],y[...,1:]).abs(),cos(a[...,:-2],y[...,2:]).abs(),
         cos(a[...,1:],y[...,:-1]).abs(),match,distance/scale,
         (avg(aa)-avg(bb))/scale,avg(a)/scale, torch.log1p(avg(aa))/3,
         avg((a==0).float()),avg(((a==0)==(y==0)).float()),
         avg((da==0).float()),avg(((da==0)==(dy==0)).float())]
    return torch.stack(z,-1)


def describe(raw,y):
    op,l,r,roles = schema(raw.shape[1])
    z = expressions(raw)
    h = summaries(z,y)
    left,right = h[:,l],h[:,r]
    comm = ((op>=6)&(op!=7))[None,:,None]
    u = torch.where(comm,.5*(left+right),left)
    v = torch.where(comm,torch.abs(left-right),right)
    indicator = F.one_hot(op,10).float()[None].expand(len(raw),-1,-1)
    return torch.cat([h,u,v,indicator],-1),roles,z


class Writer(nn.Module):
    def __init__(self,steps=2):
        super().__init__()
        self.steps = steps
        self.embed = nn.Sequential(nn.Linear(58,64),nn.SiLU(),nn.Linear(64,48))
        self.route = nn.Linear(48,1)
        self.update = nn.GRUCell(48,48)
        self.read = nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,x,roles):
        h = self.embed(x)
        for _ in range(self.steps):
            p = torch.sigmoid(self.route(h))
            support = roles.T@(p*h)
            weight = roles.T@p
            context = roles@(support/(1+weight))/roles.sum(-1)[None,:,None]
            h = self.update(context.flatten(0,1),h.flatten(0,1)).reshape_as(h)
        return self.read(h).squeeze(-1)


def initialize(policy):
    check(policy in ('single','live','shifted','parity'))
    torch.manual_seed(9548106)
    torch.use_deterministic_algorithms(True)
    return Writer(0 if policy=='single' else 2)


def loss(model,features,roles,rewards):
    logits = model(features,roles)
    probs = torch.softmax(rewards/4,dim=-1)
    return -(probs*F.log_softmax(logits,dim=-1)).sum(-1).mean()
