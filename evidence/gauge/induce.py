"""Infer signed additive, recurrent and interaction terms from observed sensor histories."""
import torch
from torch import nn
from torch.nn import functional as F


def evidence(x,y):
    b,n,w=x.shape
    orientation=torch.where(y[:,1].sum(1)>y[:,0].sum(1),1.,-1.)
    v=(2*y.float()-1)*orientation[:,None,None]
    s=(x%2)*2.-1
    key=x//2
    def window(a,d):
        if d>0:
            return F.pad(a[:,:,d:],(0,d))
        return F.pad(a[:,:,:d],(-d,0))
    prev=window(v,-1)
    after=window(v,1)
    a=window(v,-2)
    c=window(v,2)
    before_sign=window(s,-1)
    neighbor=window(key,-1)
    same=(neighbor//2==key//2).float()*window(torch.ones_like(v),-1)
    direction=before_sign*s
    features=torch.stack((s*v,v,s,s*v*prev,s*v*after,s*prev,s*after,v*prev,v*after,
        s*a,s*c,prev*after,s*v*a,v*a,s*c*v,same,same*direction,same*direction*v*s,
        same*direction*v*prev,window((x//2%2).float(),-1)*s*v),-1)
    rows=key.reshape(b,-1,1)
    data=features.reshape(b,-1,features.shape[-1])
    totals=v.new_zeros(b,18,data.shape[-1]).scatter_add_(1,rows.expand_as(data),data)
    count=v.new_zeros(b,18,1).scatter_add_(1,rows,torch.ones_like(rows,dtype=v.dtype))
    tags=torch.arange(18,device=x.device)
    aux=torch.stack([(tags%2).float(),(tags>=16).float()],1).expand(b,-1,-1)
    return torch.cat((totals/(count+1).sqrt(),count.log1p(),aux),2).reshape(b,9,2,-1)


class Inducer(nn.Module):
    def __init__(self,width=48,steps=2):
        super().__init__()
        self.steps=steps
        self.width=width
        self.embed=nn.Linear(23,width)
        self.query=nn.Linear(width,width)
        self.key=nn.Linear(width,width)
        self.message=nn.Linear(width,width)
        self.mix=nn.GRUCell(2*width,width)
        self.out=nn.Linear(width,3)

    def forward(self,data):
        b=data.shape[0]
        h=F.silu(self.embed(data))
        for _ in range(self.steps):
            flat=h.reshape(b,18,self.width)
            prob=(self.query(flat)@self.key(flat).transpose(1,2)/self.width**.5).softmax(-1)
            msg=prob@self.message(flat)
            joined=torch.cat((h.flip(2).reshape_as(flat),msg),-1)
            h=self.mix(joined.flatten(0,1),flat.flatten(0,1)).reshape_as(h)
        return 32*torch.tanh(self.out(h)/2)


def nearest(z):
    return z.sign()*(z.abs()+.5).floor()


def quantize(z):
    return z+(nearest(z)-z).detach()


def simulate(coef,x,hard=True):
    b,n,w=x.shape
    p=quantize(coef) if hard else coef
    a,f,c=p.reshape(b,18,3)[torch.arange(b)[:,None,None],x//2].unbind(3)
    sign=(2*(x%2)-1).float()
    u=a*sign/16
    h=(f+c*sign)/16
    z=torch.zeros_like(u[:,:,0])
    out=[]
    for t in range(w):
        z=torch.tanh(u[:,:,t]+z*h[:,:,t])
        if hard:
            z=quantize(32*z)/32
        out.append(z)
    return torch.stack(out,2)


def loss(net,x,y,n,shift=False,hard=True):
    if not 4<=n<=24:
        raise ValueError('prefix')
    c=net(evidence(x[:,:n],y[:,:n]))
    z=simulate(c,torch.cat((x[:,:n],x[:,24:]),1),hard)
    a=z.new_tensor([.4,.4,.5,.5,.6,.6])
    b=z.new_tensor([.34,-.34]*3)
    p=a[:,None]+z[:,:n].flatten(1)[:,None,:]*b[:,None]
    u=y[:,:n].flatten(1)[:,None,:]
    weights=torch.log(torch.where(u.bool(),p,1-p)).sum(2).softmax(1)
    pred=(weights@a)[:,None,None]+(weights@b)[:,None,None]*z[:,n:]
    target=y[:,24:].float()
    if shift:
        target=target.roll(1,0)
    return F.binary_cross_entropy(pred,target),((pred-target)**2).mean(),c
