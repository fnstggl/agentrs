"""Combine edits, deduplicate by exact coefficients, and extract prefix-only descriptors."""
from itertools import product
import numpy as np
from lab.regulated import CURVE
from .records import require

TOKENS=tuple(product(range(4),range(3),range(2),range(3)))
CURV=np.array(CURVE,dtype=np.int16)
GRID=np.array([(a,b) for a in (.4,.5,.6) for b in (.34,-.34)])


def half(v):
    return np.sign(v)*((np.abs(v)+1)//2)


def variants(raw):
    w=np.asarray(raw,np.int16).reshape(-1,9,2,3).copy()
    w[:,:,:,0]*=np.where(w[:,8,0,0]<0,-1,1)[:,None,None]
    out=[]
    for d,b,f,c in TOKENS:
        t=w.copy()
        if d==1:
            t[:,:,1,0]=t[:,:,0,0]
        if d==2:
            t[:,:,:,0]=half(t[:,:,:,0].sum(2,keepdims=True))
        if d==3:
            t[:,:,:,0]=18
        if b==1:
            t[:,:,:,1]=half(t[:,:,:,1])
        if b==2:
            t[:,:,:,1]=0
        if f==1:
            t[:,:,1,0]=0
        if c==1:
            t[:,:,:,2]=0
        if c==2:
            t[:,:,1,2]=half(t[:,:,0,0])
            t[:,:,0,2]=0
        out.append(t.reshape(len(w),18,3))
    bank=np.stack(out,axis=1)
    unique=np.zeros(bank.shape[:2],bool)
    for i,z in enumerate(bank):
        unique[i,np.unique(z.reshape(len(TOKENS),-1),axis=0,return_index=True)[1]]=True
    return bank,unique


def forecast(bank,x):
    # Batch blocks by candidate. The tanh table and integer arithmetic
    # are the same as those used by D01, prior to fitting a head.
    n,b,w=x.shape
    z=np.zeros((n,len(TOKENS),b),np.int16)
    words=x.astype(np.int16).transpose(2,0,1)
    index=np.arange(n)[:,None,None]
    choice=np.arange(len(TOKENS))[None,:,None]
    result=[]
    for v in words:
        a,h,c=np.moveaxis(bank[index,choice,v[:,None,:]//2],-1,0)
        s=(2*(v%2)-1)[:,None,:]
        z=CURV[a*s*32+(h+c*s)*z+3072]
        result.append(z)
    return np.stack(result,-1)


def fit(z,y):
    # Sufficient counts per integer state. Avoid an extra lookup per head.
    n,b=z.shape[:2]
    a=z.reshape(n*b,-1).astype(np.int32)+32
    address=a+65*np.arange(n*b,dtype=np.int32)[:,None]
    total=np.bincount(address.ravel(),minlength=n*b*65).reshape(n,b,65)
    on=np.broadcast_to(y[:,None],z.shape).reshape(a.shape)
    yes=np.bincount(address.ravel(),on.ravel(),minlength=n*b*65).reshape(n,b,65)
    p=GRID[:,0]+np.arange(-32,33)[:,None]*GRID[:,1]/32
    ll=yes@np.log(p)+(total-yes)@np.log1p(-p)
    peak=ll.max(-1,keepdims=True)
    w=np.exp(ll-peak)
    mass=w.sum(-1,keepdims=True)
    return (w/mass)@GRID,(peak+np.log(mass/6))[...,0]/a.shape[-1]


def predict(head,z):
    return head[...,0,None,None]+head[...,1,None,None]*z/32


def summaries(bank,unique,x,y,z):
    b=len(x)
    head,ll=fit(z,y)
    p=predict(head,z)
    init=np.broadcast_to(p[:,:1],p.shape)
    known=np.broadcast_to(y[:,None],p.shape)
    err=known-p
    sign=2*(x[:,None]%2)-1
    fmt=(x[:,None]%4>=2)
    previous=np.pad(err[:,:,:,:-1],((0,0),(0,0),(0,0),(1,0)))
    old=np.pad(z[:,:,:,:-1],((0,0),(0,0),(0,0),(1,0)))/32
    def avg(v):
        return v.mean((-2,-1))
    orient=np.where(head[...,1]<0,-1,1)
    length=np.count_nonzero(bank,axis=(2,3))
    fields=[ll,ll-ll[:,:1],head[...,0],np.abs(head[...,1]),avg(err*err),
           avg(abs(err)),avg(err*previous),avg(old*err)*orient,avg(sign*err)*orient,
           avg(sign*old*err),avg(abs(p-init)),avg(abs(z))/32,avg(z==0),
           avg((z!=0)&(old==0)),length/54,
           avg((p-init)**2),avg((p-.5)**2),avg((z/32-old)**2)]
    for use in (fmt,~fmt):
        fields.extend([avg(use*err**2),avg(use*old*err)*orient,avg(use*err*previous),
                       avg(use*abs(p-init)),avg(use*abs(z))/32,avg(use*err*old*sign)])
    weights=bank.reshape(b,len(TOKENS),9,2,3)/16
    for f in range(2):
        for j in range(3):
            w=weights[:,:,:,f,j]
            fields.extend([w.mean(2),abs(w).mean(2),w.std(2)])
    same=(x[:,:,1:]//4==x[:,:,:-1]//4)
    same_sign=x[:,:,1:]%2==x[:,:,:-1]%2
    info=np.column_stack([avg(fmt)[:,0],avg(same),avg(same_sign),avg(x>=32),avg(y),
                          avg((y[:,:,1:]==y[:,:,:-1])==same_sign),unique.sum(1)/72])
    atom=np.concatenate([np.eye(max(col)+1)[list(col)] for col in zip(*TOKENS)],axis=1)
    feat=np.concatenate((np.stack(fields,axis=-1),
            np.broadcast_to(info[:,None],(b,len(TOKENS),info.shape[-1])),
            np.broadcast_to(atom,(b,*atom.shape))),axis=2).astype(np.float32)
    require(np.isfinite(feat).all(),'features')
    return feat,head,ll,length


def explore(weights,x,y):
    t=np.asarray(x)
    bank,mask=variants(weights)
    states=forecast(bank,t)
    features,head,ll,length=summaries(bank,mask,t,np.array(y),states)
    return bank,mask,features,head,ll,length,states
