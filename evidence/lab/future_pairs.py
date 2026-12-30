"""Infer predictive distinctions from sparse terminal observations only."""
from itertools import product
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .graph import check


def continuations(a):
    return tuple((x,) for x in range(a))+tuple(product(range(a),repeat=2))


def encode(rows,a=3,length=8):
    check(1<=len(rows)<=64 and 1<=a<=8 and 1<=length<=32)
    obs={}
    events={}
    for word,b in rows:
        check(0<len(word)<=length and type(b) is int and b in (0,1))
        for x in word:
            check(type(x) is int and 0<=x<a)
            events.setdefault(x,len(events))
        check(obs.setdefault(tuple(word),b)==b)
    check(len(obs)==len(rows))
    for x in range(a):
        events.setdefault(x,len(events))
    sign=rows[0][1]
    order=tuple(events)
    suffixes=tuple(tuple(order[x] for x in q) for q in continuations(a))
    width=len(suffixes)
    tokens=np.zeros((len(rows),length),np.int64)
    known=np.zeros((len(rows),1+width),np.int8)
    for i,(w,y) in enumerate(rows):
        tokens[i,:len(w)]=[1+events[x] for x in reversed(w)]
        known[i,0]=2*(y^sign)-1
        for j,q in enumerate(suffixes,1):
            v=obs.get(tuple(w)+q)
            if v is not None:
                known[i,j]=2*(v^sign)-1
    return tokens,known,order,sign


def visible(tokens,known,a):
    """Pair statistics and exact conflicts. No hidden continuation outcomes."""
    signed=known.float()
    n=signed.size(1)
    mask=signed.abs()
    shares=mask@mask.transpose(1,2)
    agreement=signed@signed.transpose(1,2)
    possible=(shares==agreement)&~torch.eye(n,dtype=torch.bool,device=known.device)
    same=(tokens[:,:,None,:3]==tokens[:,None,:,:3])&(tokens[:,:,None,:3]>0)
    relative=torch.cat((same.float(),shares.unsqueeze(-1)/4,
                        agreement.unsqueeze(-1)/4,(shares!=agreement).unsqueeze(-1)),dim=-1)
    # At every node keep the observed continuation mask as well as direction.
    word=F.one_hot(tokens.long(),a+1)[...,1:].flatten(2).float()
    return torch.cat((word,signed,mask),dim=2),relative,possible


class PairNet(nn.Module):
    def __init__(self,a=3,length=8,units=32,pair=12,steps=2):
        super().__init__()
        self.a=a
        self.steps=steps
        self.units=units
        width=a*(a+1)
        self.embed=nn.Sequential(nn.Linear(a*length+2*(1+width),units),nn.SiLU())
        self.src=nn.Linear(units,pair)
        self.rel=nn.Linear(6,pair)
        self.shared=nn.Sequential(nn.Linear(pair,pair),nn.SiLU())
        self.recur=nn.GRUCell(2*pair,units)
        self.future=nn.Linear(units,width)
        self.split=nn.Linear(pair,1)

    def forward(self,tokens,known):
        vertex,edge,eligible=visible(tokens,known,self.a)
        h=self.embed(vertex)
        r=self.rel(edge)
        for i in range(self.steps+1):
            x=self.src(h)
            pair=self.shared(F.silu(x[:,:,None,:]+x[:,None,:,:]+r))
            if i==self.steps:
                break
            msg=torch.cat((pair.mean(2),pair.amax(2)),dim=-1)
            h=self.recur(msg.flatten(0,1),h.flatten(0,1)).reshape_as(h)
        return self.future(h),self.split(pair).squeeze(-1),eligible


def targets(bits):
    # Bits obtained by measured extensions, following the same canonical order.
    x=bits.float()
    mass=x.sum(-1)
    cross=x@x.transpose(1,2)
    return (mass[:,None,:]+mass[:,:,None]>2*cross).float()


def cost(model,batch,rotate=False):
    tokens,known,bits=batch
    out,split,eligible=model(tokens,known)
    if rotate:
        bits=bits.roll(1,0)
    return (F.binary_cross_entropy_with_logits(out,bits.float(),reduction='none')*
            (known[:,:,1:]==0)).sum()/(known[:,:,1:]==0).sum().clamp_min(1)+(
            F.binary_cross_entropy_with_logits(split,targets(bits),reduction='none')*
            eligible).sum()/eligible.sum().clamp_min(1)


@torch.inference_mode()
def forecast(model,rows):
    tokens,known,order,sign=encode(rows,model.a)
    y,p,mask=model(torch.from_numpy(tokens)[None],torch.from_numpy(known)[None])
    y=y[0].sigmoid().numpy()
    if sign:
        y=1-y
    suffixes=[tuple(order[x] for x in q) for q in continuations(model.a)]
    col=[suffixes.index(q) for q in continuations(model.a)]
    return y[:,col],p[0].sigmoid().numpy(),mask[0].numpy()
