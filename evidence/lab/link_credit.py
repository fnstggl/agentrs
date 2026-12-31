"""Predict effects from public probes. Pair credit requires a measured anchor."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .bindings import fields,unpack
from .prefill import check,OBSERVED,probe


def features(x,y,slots=7):
    _,_,*items = unpack(x,y)
    n = 3*slots
    a = fields(*items,width=n,slots=slots)
    a /= [6,2,1,1,1,6,1]
    return a.transpose(1,2,0,3).reshape(n,n,14).clip(-3,3).astype('<f4')


def effects(y,w,r,q,future):
    check(len(set(w))==len(set(r))==len(w)==len(r)==4)
    check(q==[probe([(u,2)],b) for u in w for b in r] and len(future)==16)
    z = np.asarray(future).reshape(4,4)
    check(y[0] in (1,5))
    if y[0]==5:
        z = 6-z
    v = np.array(r)%7
    miss,hit = z==OBSERVED[v,0],z==OBSERVED[v,2]
    check((miss^hit).all())
    return hit.astype('<f4')


class Relations(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.message = nn.Linear(d,d)
        self.read = nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,1))

    def forward(self,h):
        # First axis after batch indexes the common intervention.
        v = self.message(h)
        count = v.sum(1)
        both = torch.einsum('bijd,bikd->bjkd',v,v)
        pair = torch.cat([both,count[:,:,None]+count[:,None,:]],dim=-1)
        return self.read(pair).squeeze(-1)


class Joint(nn.Module):
    def __init__(self,mode,d=24):
        super().__init__()
        check(mode in ('live','blind','individual','shuffled'))
        self.mode = mode
        self.embed = nn.Sequential(nn.Linear(14,d),nn.SiLU())
        self.writers = Relations(d)
        self.readers = Relations(d)
        self.update = nn.Sequential(nn.Linear(3*d,d),nn.SiLU(),nn.Linear(d,d))
        self.link = nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,1))

    def forward(self,x):
        b,n,m,f = x.shape
        check(n==m and n%3==0 and n>=9 and f==14)
        if self.mode=='blind':
            x = x*x.new_tensor([0,1,0,0,0,0,0]*2)
        h = self.embed(x)
        diag = torch.eye(n,dtype=torch.bool,device=h.device)
        lp,rp = -math.log(n//3-1),-math.log((n-3)/2)
        def weight(a):
            w = a.sigmoid().masked_fill(diag,0.)
            return w/w.sum(-1,keepdim=True).clamp(min=1.)
        def relations():
            info = h if self.mode!='individual' else h*0.
            return self.writers(info.transpose(1,2))+lp,self.readers(info)+rp
        for _ in range(2):
            ww,rr = relations()
            peers = torch.einsum('bij,bjkd->bikd',weight(ww),h)
            other = torch.einsum('bkj,bijd->bikd',weight(rr),h)
            if self.mode=='individual':
                peers,other = peers*0.,other*0.
            h = h+self.update(torch.cat([h,peers,other],dim=-1))
        ww,rr = relations()
        return self.link(h).squeeze(-1)+lp,ww,rr


def initialize(mode='live'):
    torch.manual_seed(16996350)
    torch.use_deterministic_algorithms(True)
    return Joint(mode)


def conditional(score,samples):
    # Ordered pairs of different columns. A row must show an effect
    # on the first column before it can teach about the second.
    positive = samples.transpose(1,2)@samples
    count = samples.sum(1)[:,:,None]
    valid = ~torch.eye(score.shape[-1],dtype=torch.bool,device=score.device)
    terms = count*F.softplus(score)-positive*score
    return (terms*valid).sum()/(count*valid).sum().clamp(min=1.)


def loss(net,x,w,r,y):
    e,ww,rr = net(x)
    b = torch.arange(len(x))[:,None,None]
    def grid(a,u,v):
        return a[b,u[:,:,None],v[:,None,:]]
    first = F.binary_cross_entropy_with_logits(grid(e,w,r),y)
    readers = conditional(grid(rr,r,r),y)
    writers = conditional(grid(ww,w,w),y.transpose(1,2))
    return first+.5*(readers+writers)


@torch.no_grad()
def scores(net,x,y):
    a = torch.from_numpy(features(x,y))[None]
    e,_,r = net(a)
    links = (e[0].double()+math.log(6)).clamp(-10,10).numpy()
    rel = (r[0].double()+math.log(9)).clamp(-10,10).numpy()
    if net.mode=='individual':
        rel.fill(0.)
    check(np.isfinite(links).all() and np.isfinite(rel).all())
    return [(links,rel)]*2
