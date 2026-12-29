"""Shared operations learned from anonymous tasks, reused under unknown wiring.

No true graphs, operation identities or test targets enter the investigator.
All graphs are folds over ordered distinct input columns. The system can
change both the parameters of its operation and the graph using it.
"""
from dataclasses import dataclass
from functools import lru_cache
import itertools

import torch


@lru_cache(None)
def graphs(d, depth):
    return torch.tensor(list(itertools.permutations(range(d), depth)))


@dataclass(frozen=True)
class Bank:
    weights: torch.Tensor  # [starts,8]
    oscillating: torch.Tensor  # [starts]

    def take(self, idx):
        return Bank(self.weights[idx].reshape(-1,8), self.oscillating[idx].reshape(-1))

    def join(self, other):
        return Bank(torch.cat((self.weights,other.weights)), torch.cat((self.oscillating,other.oscillating)))


def step(bank,a,b):
    if hasattr(bank,'apply'):
        return bank.apply(a,b)
    # first dimension indexes different instructions
    w=bank.weights.reshape(len(bank.weights),8,*([1]*(a.ndim-1)))
    h=w[:,0]+a*w[:,1]+b*w[:,2]+a*b*w[:,3]+a*a*(w[:,4]+b*w[:,6])+b*b*(w[:,5]+a*w[:,7])
    return torch.where(bank.oscillating.reshape(-1,*([1]*(a.ndim-1))),h.sin(),h.tanh())


def execute(bank,X,g,inner=None):
    # X [tasks,rows,d], result [instructions,tasks,graphs,rows]
    if hasattr(bank,'evaluate'):
        assert inner is None
        return bank.evaluate(X,g)
    x=X.transpose(1,2)
    a=x[:,g[:,0]][None]
    for j in range(1,g.shape[1]):
        op=inner if inner is not None and j<g.shape[1]-1 else bank
        a=step(op,a,x[:,g[:,j]][None])
    return a


def fit(z,y,ridge=.0001):
    ym,zm=y.mean(-1,True),z.mean(-1,True)
    zc=z-zm
    cov=(zc*(y-ym)).sum(-1,True)
    slope=cov/(zc.square().sum(-1,True)+ridge)
    loss=((y-ym).square().sum(-1,True)-cov*slope).clamp_min(0)
    return loss[...,0],slope,ym-slope*zm


def profile(bank,X,Y,maxdepth):
    return torch.cat([fit(execute(bank,X,graphs(X.shape[-1],k)),Y[None,:,None,:])[0]
                      for k in range(2,maxdepth+1)],-1)/X.shape[1]


def optimize(bank,X,Y,maxdepth,steps,rate,seed):
    w=bank.weights.clone().requires_grad_()
    live=Bank(w,bank.oscillating)
    opt=torch.optim.Adam([w],lr=rate)
    gen=torch.Generator().manual_seed(seed)
    for t in range(steps):
        ids=torch.randint(len(X),(3,),generator=gen)
        loss=profile(live,X[ids],Y[ids],maxdepth)
        temperature=.015*(.05**(t/steps))
        obj=(-temperature*torch.logsumexp(-loss/temperature,dim=-1)).mean(1).sum()
        opt.param_groups[0]['lr']=rate*(1-.8*t/steps)
        opt.zero_grad()
        obj.backward()
        opt.step()
    return Bank(w.detach(),bank.oscillating)


def propose(X,Y,seed,steps=160,starts=12,refine=6):
    """All tasks have unknown graph length. Search both sign and order."""
    gen=torch.Generator().manual_seed(seed)
    initial=Bank(torch.randn(starts,8,generator=gen)*.72, torch.arange(starts)%2==1)
    binary=optimize(initial,X,Y,2,steps,.055,seed+1)
    perm=[0,2,1,3,5,4,7,6]
    v=binary.weights
    pool=Bank(torch.cat([v,-v,v[:,perm],-v[:,perm]]),binary.oscillating.repeat(4))
    loss=profile(pool,X,Y,3).amin(-1).mean(1)
    # Preserve alternatives from each activation until after composition.
    order=loss.argsort()
    idx=torch.cat([order[pool.oscillating[order]==b][:refine//2] for b in (False,True)])
    candidates=optimize(pool.take(idx),X,Y,3,steps,.033,seed+2)
    return candidates,profile(candidates,X,Y,3).amin(-1).mean(1)


def learn(X,Y,seed,**kw):
    pool,loss=propose(X,Y,seed,**kw)
    return pool.take(loss.argmin())


@dataclass
class Host:
    X: torch.Tensor
    y: torch.Tensor
    offers: torch.Tensor
    reveal: object

    def buy(self,i):
        y=self.reveal(i)
        self.X=torch.cat((self.X,self.offers[i:i+1]))
        self.y=torch.cat((self.y,y.view(1)))
        return y


@dataclass(frozen=True)
class Policy:
    buyer: str="variance"
    limit: int=4
    forced: tuple=()
    ridge: float=.03
    retention: float=0.


@dataclass(frozen=True)
class Circuit:
    op: Bank
    inputs: tuple
    ridge: float


def deploy(art,env,judge,inner=None):
    """Fresh readout. No posterior information from the investigator."""
    g=torch.tensor([art.inputs])
    z=execute(art.op,env.X[None],g,inner).flatten()
    _,a,b=fit(z,env.y,art.ridge)
    return a*execute(art.op,judge[None],g,inner).flatten()+b


def run(bank,env,policy,budget):
    if len(set(policy.forced))!=len(policy.forced) or not 0<=budget<=len(env.offers):
        raise ValueError('invalid purchase budget or duplicate forced rows')
    if policy.forced and (len(policy.forced)!=budget or min(policy.forced)<0 or max(policy.forced)>=len(env.offers)):
        raise ValueError('invalid forced schedule')
    d=env.X.shape[-1]
    gs=[graphs(d,k) for k in range(2,policy.limit+1)]
    options=[tuple(p) for g in gs for p in g.tolist()]
    joined=torch.cat([env.X,env.offers])
    Z=torch.cat([execute(bank,joined[None],g)[:,0] for g in gs],1).flatten(0,1)
    past,offers=Z.split([len(env.X),len(env.offers)],1)
    used=torch.zeros(len(env.offers),dtype=torch.bool)
    trace=[]
    for t in range(budget+1):
        loss,a,b=fit(past,env.y,policy.ridge)
        # A mild prior on the magnitude of output slopes prevents tiny
        # in-sample oscillations from getting arbitrarily large gains.
        temp=max(.006,1.8*float(loss.min())/(len(env.y)-2))
        logits=-loss/temp
        logits[:len(options)]+=policy.retention
        p=torch.softmax(logits,0)
        ix=int(logits.argmax())
        art=Circuit(bank.take(ix//len(options)),options[ix%len(options)],policy.ridge)
        if t==budget:
            break
        estimates=a*offers+b
        mu=p@estimates
        var=p@estimates.square()-mu.square()
        if policy.forced:
            j=policy.forced[t]
        elif policy.buyer=='variance':
            j=int(var.masked_fill(used,-torch.inf).argmax())
        elif policy.buyer=='passive':
            j=t
        else:
            raise ValueError(policy.buyer)
        if used[j]:
            raise ValueError('duplicate')
        used[j]=True
        trace.append(dict(row=int(j),before=art,forecast=float(estimates[ix,j]),mixture=float(mu[j]),
                          disagreement=float(var[j]),hypothesis=ix,bank=ix//len(options)))
        answer=env.buy(j)
        trace[-1]['error']=float(answer-estimates[ix,j])
        past=torch.cat([past,offers[:,j:j+1]],1)
    return art,trace,dict(index=ix,bank=ix//len(options),p=p,graphs=len(p),loss=float(loss[ix]))
