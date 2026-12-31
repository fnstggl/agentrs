"""Predict measured editing returns from order amounts and public incidence."""
import numpy as np
import torch
from torch import nn
from .records import require


def incidence(size,x,y):
    x=np.asarray(x,int)
    y=np.abs(np.asarray(y,int))
    batch,k=y.shape
    require(x.shape==(batch,k,8) and 1<=k<=32 and 4<=size<=24 and
            x.min()>=0 and x.max()<4*size and y.max()<=8,'network input')
    tick=(x%4+1).cumsum(2)
    route=x//4
    a,b=np.triu_indices(8,1)
    d=tick[:,:,b]-tick[:,:,a]
    u,v=route[:,:,a],route[:,:,b]
    shortest=np.minimum(u,v)
    longest=np.maximum(u,v)
    i,j,h=np.where((d<=3)&(shortest!=longest))
    cells=((i*k+j)*size+shortest[i,j,h])*size+longest[i,j,h]
    keys,r=np.unique(cells,return_inverse=True)
    amount=np.bincount(3*r+d[i,j,h]-1,minlength=3*len(keys)).reshape(-1,3)
    origin,pair=divmod(keys,size*size)
    multiplicity=amount.sum(1)
    # Summaries are insensitive to route IDs and the number of other examples.
    cov=np.stack([np.bincount(origin[multiplicity==z],minlength=batch*k)
                  for z in range(1,5)],1).reshape(batch,k,4)
    self_hit=np.stack([np.sum((d==s)&(u==v),axis=2)for s in (1,2,3)],2)
    seen=np.sort(route,axis=2)
    n=(np.diff(seen,axis=2)!=0).sum(2)
    common=np.concatenate([np.eye(9)[y],self_hit/4,cov/4,n[:,:,None]/7,
                           ((y-4)/4)[:,:,None]],2)
    g=common.reshape(batch*k,-1)
    features=np.column_stack([g[origin],np.minimum(amount,4)/4,
                              np.eye(5)[np.minimum(multiplicity,5)-1]])
    src=(origin//k)*size*size
    target=src+pair
    blink=((n==0)&(x%4==1).all(2))
    signal=(common*blink[:,:,None]).sum(1)/np.maximum(1,blink.sum(1)[:,None])
    global_features=np.column_stack([common.mean(1),signal])
    return (torch.from_numpy(features.astype('f')),torch.from_numpy(target),
            torch.from_numpy(global_features.astype('f')))


class Relation(nn.Module):
    def __init__(self,width=16):
        super().__init__()
        self.feature=nn.Sequential(nn.Linear(26,32),nn.SiLU(),nn.Linear(32,width))
        self.law=nn.Sequential(nn.Linear(36,24),nn.SiLU(),nn.Linear(24,width))
        self.bind=nn.Linear(width*2,width)
        self.send=nn.Linear(width,4)
        self.update=nn.Sequential(nn.Linear(width+8,width),nn.SiLU(),nn.Linear(width,width))
        self.edge=nn.Linear(width,1)
        self.clock=nn.Linear(width,1)

    def forward(self,size,public,steps=2):
        feature,target,global_features=public
        b=len(global_features)
        ctx=self.law(global_features)
        messages=self.feature(feature)
        base=ctx.new_zeros((b*size*size,messages.shape[1]))
        base=base.index_add(0,target,messages).view(b,size,size,-1)
        z=base+base.transpose(1,2)
        c=ctx[:,None,None,:].expand_as(z)
        h=torch.tanh(self.bind(torch.cat([z,c],3)))
        mask=1-torch.eye(size)
        for _ in range(steps):
            send=torch.tanh(self.send(h)).permute(0,3,1,2)*mask
            via=(send@send.transpose(-2,-1)).permute(0,2,3,1)/size**.5
            node=send.mean(3).transpose(1,2)
            neigh=node[:,:,None,:]+node[:,None,:,:]
            h=h+self.update(torch.cat([h,via,neigh],3))
        return torch.tanh(self.edge(h)[:,:,:,0])*mask,torch.tanh(self.clock(ctx)[:,0])


def sample(scores,ids):
    edge,clock=scores
    a,b=ids[:,:7].transpose(2,0,1)
    return torch.cat([edge[np.arange(len(ids))[:,None],a,b],clock[:,None]],1)
