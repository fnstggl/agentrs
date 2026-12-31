"""Direct removed-observation Gaussian solves and a numerical derivative challenge."""
from itertools import product
import math
from pathlib import Path
import sys
import numpy as np

import torch
from torch.nn import functional as F

if __package__:
    from . import ep_replay as replay
else:
    import ep_replay as replay

FLAGS=np.array(list(product((False,True),repeat=3)))


def cdf(z):
    return np.fromiter((.5*math.erfc(-t/math.sqrt(2)) for t in z.flat),
                       dtype=float,count=z.size).reshape(z.shape)


def scalar_statistics(a,sd,p):
    # Integrate each side of zero. Keep the negative weight separately to avoid
    # subtracting nearly equal positive numbers in the upper tail.
    b,r,k=a.shape
    above,below=cdf(a),cdf(-a)
    masses=np.where(FLAGS[None,None,:,:],above[:,:,None,:],below[:,:,None,:])
    joint=masses.prod(axis=3)*np.maximum(p,1.e-24)
    total=joint.sum(axis=2,keepdims=True)
    right,left=(joint@FLAGS)/total,(joint@(~FLAGS))/total
    phi=np.exp(-a*a/2)/math.sqrt(2*math.pi)
    plus,minus=phi/above,phi/below
    # Standardized first and raw second moments, measured about the cavity centre.
    d=right*plus-left*minus
    v=right*(1-a*plus)+left*(1+a*minus)-d**2
    fraction=np.clip(v,.03,1.)
    tau=(1/fraction-1)/(sd**2)
    eta=((a+d)/fraction-a)/sd
    return tau,eta,d,1-fraction,right,v


def direct(params,z,p,q,rounds,learned=True,initial=None):
    # Form a separate 16x16 linear system for every cavity from scratch.
    z,p,q=[np.asarray(a,dtype=np.float64) for a in (z,p,q)]
    b,r,k,d=z.shape
    x=z.reshape(b,r*k,d)/4
    outer=x[...,None]*x[...,None,:]
    stages=[]
    tau=np.zeros((b,r*k))
    eta=tau.copy()
    if initial is not None:
        for a,t in zip(initial,(tau,eta)):
            t[:,:a.shape[1]]=a
    _,w1,b1,w2,b2=params
    bounds=dict(max_q=0.,negative=0,lowvar=0)
    eye=np.eye(d)
    for t in range(rounds+1):
        matrices=outer*tau[...,None,None]
        forces=x*eta[...,None]
        joint=eye+matrices.sum(axis=1)
        offset=forces.sum(axis=1)
        cov=np.linalg.solve(joint,np.broadcast_to(eye,joint.shape))
        mean=np.linalg.solve(joint,offset[...,None])[...,0]
        if t:
            stages.append(mean)
        if t==rounds:
            break
        cavity=joint[:,None,:,:]-matrices
        rhs=np.stack((x,offset[:,None,:]-forces),axis=-1)
        projected=(np.linalg.solve(cavity,rhs)*x[...,None]).sum(axis=2)
        sd=np.sqrt(projected[...,0]).reshape(b,r,k)
        standard=projected[...,1].reshape(b,r,k)/sd
        bounds['max_q']=max(bounds['max_q'],float(abs(standard).max()))
        a=np.clip(standard,-14,14)
        dt,de,delta,shrink,right,frac=scalar_statistics(a,sd,p)
        bounds['negative']+=int((frac>1+1.e-10).sum())
        bounds['lowvar']+=int((frac<.03).sum())
        if learned:
            var=(outer*cov[:,None]).sum(axis=(2,3))
            center=(x*mean[:,None]).sum(axis=-1)
            vec=np.stack([abs(a),sd,abs(delta),a*delta,shrink,abs(2*right-1),
                          (var*tau).reshape(a.shape),abs(center).reshape(a.shape),
                          np.full(a.shape,t/rounds)],axis=-1)
            hidden=np.tanh(vec@w1.T+b1)
            gains=np.exp(.7*np.tanh(hidden@w2.T+b2))
            dt*=gains[...,0]
            de*=gains[...,1]
        tau=.5*(tau+dt.reshape(b,-1))
        eta=.5*(eta+de.reshape(b,-1))
    ask=q/4
    signed=(ask*mean[:,None]).sum(-1)
    uncertainty=(ask*(ask@cov)).sum(-1)
    ratio=np.clip(signed/(.025+uncertainty)**.5,-10,10)
    logits=np.log(cdf(ratio)/cdf(-ratio))
    return (np.stack(stages),cov,tau,eta,logits),bounds


def compare(p,batch,rounds,adjust=True,initial=None):
    z,prob,q,y=batch
    params=[x.detach().numpy() for x in p.values()]
    raw=tuple(v.numpy() for v in (z,prob,q))
    ans,bounds=direct(params,*raw,rounds,adjust,initial)
    with torch.no_grad():
        path,cov,sites=result=replay.regress(p,z,prob,rounds,adjust,initial)
        got=(path,cov,*sites,replay.logits_of(result,q))
        diffs={}
        for k,m,u in zip(('mean','cov','tau','eta','logits'),ans,got,strict=True):
            diffs[k]=float(np.max(abs(m-u.numpy())))
            replay.check(np.allclose(m,u.numpy(),rtol=1.e-7,atol=1.e-8),('equations',k,diffs[k]))
    return dict(rounds=rounds,adjust=adjust,comparisons=z.shape[0]*z.shape[1]*3,
                errors=diffs,**bounds)


def directional(p,batch):
    z,prob,q,y=batch
    params=[x.detach().numpy() for x in p.values()]
    raw=tuple(v.numpy() for v in (z,prob,q))
    values=replay.logits_of(replay.regress(p,z,prob),q)
    loss=F.binary_cross_entropy_with_logits(values,y.double())
    gradients=torch.autograd.grad(loss,list(p.values())[1:])
    rg=np.random.default_rng(11571)
    checks=[]
    def independent(weights):
        value=direct(weights,*raw,6)[0][-1]
        return float(np.logaddexp(0,value*(1-2*y.numpy())).mean())
    replay.check(abs(float(loss.detach())-independent(params))<1.e-9,'reserved loss')
    for j in range(1,5):
        v=rg.standard_normal(params[j].shape)
        v/=np.linalg.norm(v)
        back=float(np.sum(v*gradients[j-1].numpy()))
        plus,minus=params.copy(),params.copy()
        h=1.e-5
        plus[j]=params[j]+h*v
        minus[j]=params[j]-h*v
        numeric=(independent(plus)-independent(minus))/(2*h)
        replay.check(abs(back-numeric)<1.e-7,('derivative',back,numeric))
        checks.append(dict(back=back,numeric=numeric,error=abs(back-numeric)))
    return checks


def run(root,cache=None):
    replay.configure()
    keys,arrays=replay.arrays_at(root,cache)
    batch=replay.prepare([x[:90] for x in arrays])
    holdout=replay.prepare([x[9000:] for x in arrays])
    p=replay.initial()
    opt=[(torch.zeros_like(t),torch.zeros_like(t)) for t in p.values() if t.requires_grad]
    for i in range(1,7):
        ix=torch.randperm(90,generator=torch.Generator().manual_seed(8171+i))
        replay.update(p,opt,tuple(x[ix] for x in batch),i)
    record=replay.json.loads((root/'ep-trained-100.json').read_bytes())
    replay.check(replay.token(p)==record['final'],'tiny learner identity')
    sample=tuple(t[::29] for t in holdout)
    comparisons=[compare(p,sample,k,a) for k,a in ((1,False),(6,False),(6,True),(48,False))]
    gradient=directional(p,tuple(t[:6] for t in sample))
    with torch.no_grad():
        z,prob,q,y=sample
        half=replay.regress(p,z[:,:12],prob[:,:12])
        old=half[-1]
    warm=compare(p,sample,6,True,initial=old)
    return dict(input=keys,weights=replay.exact(p.values()),independent=comparisons,
                derivatives=gradient,warm=warm)


if __name__=='__main__':
    print(replay.plain(run(*map(Path,sys.argv[1:]))).decode())
