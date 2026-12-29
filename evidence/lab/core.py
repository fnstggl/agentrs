"""Single shared GRU. NumPy derivatives are checked against finite differences.
Mean and squared features are an engineered inductive bias from the calibration.
"""
from typing import NamedTuple
import numpy as np
from .adapter import A,F

W=32
H=128
I=2*W+1


class State(NamedTuple):
    local:np.ndarray
    memory:np.ndarray


def zero(n):
    return np.zeros((n,H),np.float32)


def restart(memory):
    return State(zero(len(memory)),memory.copy())


def matrix(r,m,n):
    return (r.normal(size=(m,n))/np.sqrt(m)).astype(np.float32)


def init(seed):
    r=np.random.default_rng(seed)
    w={}
    for name,m,n in [('obs',F,W),('pool',3*W,W),('cmd',W+A,W),
                     ('gates',I+H,2*H),('candidate',I+H,H)]:
        w[name]=matrix(r,m,n)
        w[name+'_b']=np.zeros(n,np.float32)
    return w


def sigmoid(x):
    return .5+.5*np.tanh(.5*x)


def cat(*args):
    return np.concatenate(args,axis=-1)


def linear(x,w):
    # A single GEMV and batched GEMM may sum in different orders.
    return np.einsum("ij,jk->ik",x,w,optimize=False)


def update(w,old,inputs,previous=None):
    x,links,actions,legal=inputs
    u=np.tanh(x@w['obs']+w['obs_b'])
    mean=u.mean(2)
    joined=cat(mean,mean**2,u[:,:,-1])
    e=np.tanh(joined@w['pool']+w['pool_b'])
    raw=cat(links@e,actions)
    z=np.tanh(raw@w['cmd']+w['cmd_b'])*legal[...,None]
    prev=np.zeros_like(legal,dtype=np.float32) if previous is None else previous
    taken=(prev[:,None,:]@z)[:,0]
    budget=np.max(actions[:,:,-1]*legal,axis=1,keepdims=True)
    context=cat(e.mean(1),taken,budget)
    az=cat(context,old)
    reset,gate=np.split(sigmoid(linear(az,w['gates'])+w['gates_b']),2,axis=-1)
    ah=cat(context,reset*old)
    candidate=np.tanh(linear(ah,w['candidate'])+w['candidate_b'])
    h=old+gate*(candidate-old)
    return h,z,(inputs,prev,old,u,mean,joined,e,raw,z,az,reset,gate,ah,candidate)


def gradient(w,g,name,x,d):
    a=x.reshape(-1,x.shape[-1])
    b=d.reshape(-1,d.shape[-1])
    g[name]+=a.T@b
    g[name+'_b']+=b.sum(0)
    return d@w[name].T


def backward(w,g,cache,dh,dz):
    inputs,prev,old,u,mean,joined,e,raw,z,az,reset,gate,ah,candidate=cache
    x,links,actions,legal=inputs
    da=gradient(w,g,'candidate',ah,dh*gate*(1-candidate*candidate))
    dc,dro=da[:,:I],da[:,I:]
    dr=dro*old*reset*(1-reset)
    dg=dh*(candidate-old)*gate*(1-gate)
    db=gradient(w,g,'gates',az,cat(dr,dg))
    dold=dh*(1-gate)+dro*reset+db[:,I:]
    dc=dc+db[:,:I]
    dz=dz+prev[:,:,None]*dc[:,None,W:2*W]
    draw=gradient(w,g,'cmd',raw,dz*(1-z*z)*legal[...,None])
    de=links.transpose(0,2,1)@draw[:,:,:W]+dc[:,None,:W]/e.shape[1]
    dj=gradient(w,g,'pool',joined,de*(1-e*e))
    du=np.broadcast_to(((dj[:,:,:W]+2*mean*dj[:,:,W:2*W])/u.shape[2])[:,:,None,:],u.shape).copy()
    du[:,:,-1]+=dj[:,:,2*W:]
    gradient(w,g,'obs',x,du*(1-u*u))
    return dold
