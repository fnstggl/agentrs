"""Intermediate propagation reuse and an ordinary incremental constraint solver."""
from itertools import product
import marshal
import numpy as np
import torch
from torch.nn import functional as F
from scipy.linalg import cho_factor,cho_solve
from lab.waypoint import representatives
from .grammar import masks,operands
from .linear import covariance,optimize
from .records import require

CAP=8*1024*1024


def root(p,i):
    sign=1
    while abs(p[i])!=i+1:
        if p[i]<0:
            sign=-sign
        i=abs(p[i])-1
    return i,sign


def extend(p,a,b,y):
    for u,v,r in zip(a.ravel().tolist(),b.ravel().tolist(),y.ravel().tolist()):
        if not p[u]:
            p[u]=u+1
        if not p[v]:
            p[v]=v+1
        i,m=root(p,u)
        j,n=root(p,v)
        mult=m*n*r
        if i==j:
            if mult!=1:
                return False
        else:
            p[max(i,j)]=(min(i,j)+1)*mult
    return True


def update(state,x,y):
    start,bank=state or (2,{c:[0]*576 for c in representatives()})
    require(start<len(x),'prefix order')
    kept={}
    labels=[]
    truth=3-2*np.abs(y[start:])
    for code,p in bank.items():
        if not extend(p,*operands(x[start:],code),truth):
            continue
        kept[code]=p
        ids=np.flatnonzero(p)
        u,s=map(np.array,zip(*(root(p,i) for i in ids.tolist())))
        _,inv=np.unique(u,return_inverse=True)
        basis=np.eye(inv.max()+1)[inv]*s[:,None]
        if not labels:
            factor=cho_factor(covariance()[np.ix_(ids,ids)])
        e=basis.T@cho_solve(factor,basis)
        orientation,_=optimize(e,np.random.default_rng(46500+len(x)*3),32)
        signs=np.zeros(576,np.int8)
        signs[ids]=basis@orientation
        labels.append(signs)
    require(kept,'empty')
    a=np.asarray(labels)
    planes,inv=np.unique(masks(a,len(x)),axis=0,return_inverse=True)
    return (len(x),kept),([({'code':list(c)},) for c in kept],a,planes,inv),len(bank)


def second(net,grid):
    f=torch.stack([grid,grid.abs()],1)
    h=F.silu(net.start(f))
    for _ in range(2):
        h=F.silu(net.mix(torch.cat([h,f],1))+.5*h)
    return h[:,:,2:-2,2:-2]


def pieces(net,grid,memo,tiles,log):
    # Read only the previous deadline's map. Deduplicate new subproblems
    # within the current deadline before a single batched convolution.
    keys=[]
    missing={}
    ids=np.arange(-2,14)
    if tiles:
        for a in grid:
            for r,c in product((0,12),repeat=2):
                z=a[np.ix_((ids+r)%24,(ids+c)%24)]
                key=z.tobytes()
                keys.append(key)
                if key not in memo:
                    missing[key]=z
        shape=(net.width,12,12)
    else:
        for a in grid:
            key=a.tobytes()
            keys.append(key)
            if key not in memo:
                missing[key]=a
        shape=(24,24)
    log.update(requests=len(keys),old=sum(k in memo for k in keys),new=len(missing))
    if missing:
        z=torch.from_numpy(np.stack(list(missing.values()))).float()
        v=second(net,z) if tiles else net(z)
        memo.update({k:x.tobytes() for k,x in zip(missing,v.numpy())})
    h=np.frombuffer(b''.join(memo[k] for k in keys),np.float32).reshape(-1,*shape)
    if not tiles:
        return h
    batch=h.reshape(len(grid),2,2,*shape).transpose(0,3,1,4,2,5).reshape(len(grid),net.width,24,24)
    v=torch.tensor(batch)
    w=torch.from_numpy(grid).float()
    f=torch.stack([w,w.abs()],1)
    v=F.silu(net.mix(torch.cat([v,f],1))+.5*v)
    return net.end(v)[:,0].numpy()


def forecast(net,frames,method,state,log):
    a=frames.reshape(-1,24,24)
    with torch.no_grad():
        if method in ('fresh','incremental'):
            z=torch.from_numpy(a).float()
            log.update(requests=2*len(a),new=2*len(a),old=0)
            y=.5*(net(z)-net(-z)).numpy()
        else:
            require(method in ('retained','erased','cache'),'memo method')
            table=state if state is not None else {}
            v=pieces(net,np.concatenate((a,-a)),table,method!='cache',log)
            y=.5*(v[:len(a)]-v[len(a):])
            state=table if method!='erased' else None
    return y.reshape(frames.shape),state


def store(state):
    if not state:
        return b''
    blob=marshal.dumps(state)
    if type(state) is dict and len(blob)>CAP:
        keys=iter(list(state))
        while len(blob)>CAP:
            for _ in range(min(32,len(state))):
                del state[next(keys)]
            blob=marshal.dumps(state)
    require(len(blob)<=CAP,'storage')
    return blob
