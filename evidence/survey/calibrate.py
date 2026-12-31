"""Estimate an equality decision from pairs of paid continuation signs."""
import sys,json,gzip
from functools import lru_cache
import numpy as np
import torch
from .train import experience,load_net
from .records import path,pack,commit_once,measure,canonical,digest,require,CACHE

LIMITS=np.array([1,2,4,9,16,36,288])


def confidence(net,x):
    grid=torch.as_tensor(x.reshape(-1,24,24),dtype=torch.float32)
    with torch.no_grad():
        z=.5*(net(grid)-net(-grid))
        score=torch.tanh(.5*z)
        bins=torch.sign(score)*torch.ceil(score.abs()*30)
        values=torch.where(grid==0,bins,31*grid)
    return values.numpy().astype(np.int16).reshape(x.shape),digest(z.numpy().tobytes())


def learn_counts(scores,targets):
    out=np.zeros((7,2,901),np.int64)
    a=np.ascontiguousarray(scores,np.int16)
    b=np.ascontiguousarray(targets,np.int8)
    for dy,dx in [(0,j) for j in range(1,13)]+[(j,0) for j in range(1,13)]+[(1,1),(1,-1)]:
        v=np.roll(a,(dy,dx),(1,2))
        w=np.roll(b,(dy,dx),(1,2))
        product=-(v*a)
        observed=w*b
        # Both must be unknown to this input, including in the mispaired control.
        at=(observed!=0)&(product>0)&(np.abs(v)<31)&(np.abs(a)<31)
        bucket=int(np.searchsorted(LIMITS,dy*dy+dx*dx))
        codes=(observed[at]<0).astype(int)*901+product[at]
        out[bucket]+=np.bincount(codes,minlength=1802).reshape(2,-1)
    return out


def solve(counts):
    # Above the threshold predict different, at it or below predict equal.
    mistakes=counts[:,0].sum(1)[:,None]+np.cumsum(counts[:,1]-counts[:,0],1)
    best=mistakes.argmin(1)
    require((mistakes>=0).all(),'cost')
    return dict(tau=best.tolist(),errors=mistakes.min(1).tolist(),zero=mistakes[:,0].tolist(),
        n=counts.sum((1,2)).tolist())


def unit(g):
    (net,h),load=measure(load_net,g,'live',10000)
    total=np.zeros((2,7,2,901),np.int64)
    steps=[]
    def one(j):
        a,b,info=experience(g,j)
        z,seal=confidence(net,a)
        total[0]+=learn_counts(z,b)
        total[1]+=learn_counts(z,np.roll(b,1,axis=0))
        return dict(block=j,input=info['inputs'],target=info['future'],scores=seal)
    for j in range(0,100,5):
        v,cost=measure(one,j)
        steps.append(dict(v,cost=cost))
    return dict(g=g,weight=h,load=load,steps=steps,counts=total.tolist(),live=solve(total[0]),
           shifted=solve(total[1]),pooled=solve(total[0].sum(0,keepdims=True)),new_actions=0)


@lru_cache(1)
def data():
    z=json.loads(gzip.decompress(path('calibration').read_bytes()))
    require([q['g'] for q in z]==list(range(8)),'calibration')
    return z


if __name__=='__main__':
    r=CACHE/'calibration'
    r.mkdir(exist_ok=True,parents=True)
    if len(sys.argv)>1:
        for g in map(int,sys.argv[1:]):
            p=r/f'{g}.json'
            if not p.exists():
                commit_once(p,canonical(unit(g)))
            q=json.loads(p.read_bytes())
            print(g,q['live']['tau'],q['pooled']['tau'],flush=True)
    else:
        commit_once(path('calibration'),pack([json.loads((r/f'{g}.json').read_bytes()) for g in range(8)]))
