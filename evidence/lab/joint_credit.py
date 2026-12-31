"""Learn paired edits from measured changes to a partial computation."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .paired_edits import TERMS,K,changes,execute
from .rollup import BINARY,check


@lru_cache(1)
def library():
    def names(t):
        if type(t) is int:
            return {t}
        return names(t[1])|names(t[2])
    members = [[j in names(t) for j in range(6)] for t in TERMS]
    roots = [[int(type(t) is list and t[0]==op) for op in BINARY] for t in TERMS]
    return np.array(members),np.array(roots)


def syntax(parent,site,ids):
    names,roots = library()
    common = (names[ids,None,:]&names[np.asarray(parent[:4])[None,:],:]).sum(2)
    roles = np.array([*(site==j for j in range(4)),parent[4],parent[5]/2])
    return np.column_stack((np.tile(roles,(K,1)),roots[ids],common/3))


def avg(x):
    return x.mean(axis=(-2,-1),dtype=np.float32)


def error(z,y):
    e,f = np.abs(z-y),np.abs(z+y)
    flipped = f.sum(axis=(-2,-1))<e.sum(axis=(-2,-1))
    return np.where(flipped[...,None,None],f,e)


def performance(e,base):
    return [avg(e)/4,avg(e==0),avg(e[...,:1])/4,avg(e[...,:1]==0),
            avg(e[...,-1:])/4,avg(e[...,-1:]==0),avg(e<base),avg(e>base),
            avg((base>0)&(e==0)),avg((base==0)&(e>0)),avg(e-base)/4]


def single(values,y,parent,site,ids,z0,base):
    z = execute(values,changes(parent,site,ids))
    e = error(z,y)
    d = z-z0
    changed = d!=0
    features = np.column_stack([syntax(parent,site,ids),*performance(e,base),
              avg(changed),avg(np.abs(d))/4,avg(changed[...,:1]),avg(changed[...,-1:]),
              avg((base>0)&changed),avg((base==0)&changed),avg(np.abs(d[...,1:]-d[...,:-1]))/4])
    return features,d,e.sum((-2,-1))


def describe(values,y,parent,sites,ids):
    """No joint program is executed. Every feature uses current paid data."""
    parent = np.asarray(parent)
    y = np.asarray(y,dtype=np.int32)
    z0 = execute(values,parent[None,:])[0].astype(np.int32)
    base = error(z0,y)
    left,right = (single(values,y,parent,site,idx,z0,base) for site,idx in zip(sites,ids,strict=True))
    a,b = left[1][:,None],right[1][None,:]
    e = error(z0+a+b,y)
    co = (a!=0)&(b!=0)
    stats = [*performance(e,base),avg(co),avg(co&(base>0)),avg(co&(a==-b)),avg(a*b<0),
             avg(a*b>0),avg(np.abs(a+b))/4,avg((a[...,1:]!=0)&(b[...,:-1]!=0)),
             avg((a[...,:-1]!=0)&(b[...,1:]!=0))]
    x = np.concatenate((np.repeat(left[0],K,axis=0),np.tile(right[0],(K,1)),
                        np.stack(stats,-1).reshape(K*K,-1)),axis=1).astype(np.float32)
    marginal = left[2][:,None]+right[2][None,:]
    check(x.shape==(K*K,83) and np.isfinite(x).all())
    return x,marginal.flatten(),e.sum((-2,-1)).flatten()


class Scorer(nn.Module):
    def __init__(self,mode):
        super().__init__()
        check(mode in ('live','shuffled','blind','separate'))
        self.mode = mode
        self.layers = nn.Sequential(nn.Linear(83,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,x):
        if self.mode=='separate':
            a,b = torch.zeros_like(x),torch.zeros_like(x)
            a[...,:32] = x[...,:32]
            b[...,32:64] = x[...,32:64]
            return (self.layers(a)+self.layers(b)).squeeze(-1)
        if self.mode=='blind':
            x = x.clone()
            x[...,14:32] = 0
            x[...,46:] = 0
        return self.layers(x).squeeze(-1)


def initialize(mode):
    torch.manual_seed(15096350)
    torch.use_deterministic_algorithms(True)
    return Scorer(mode)


def target(row,mode):
    values = np.asarray(row['hits'],dtype=np.float32)/16 + np.asarray(row['last'],dtype=np.float32)/4
    if mode=='shuffled':
        values = np.random.default_rng(15396350+row['i']).permutation(values)
    return values


def loss(net,x,utility):
    logits = net(x)
    return -(utility.softmax(-1)*logits.log_softmax(-1)).sum(-1).mean()
