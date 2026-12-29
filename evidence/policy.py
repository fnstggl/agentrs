"""Fit a recurrent structure policy and a finite-horizon value of information model.

Practice has two counterfactual continuations for every sampled history.
Prices are nats of log loss per four-label acquisition. A blind buyer gets
the same practice and costs but never sees the question mix.
"""
import copy
from types import SimpleNamespace
import torch
from torch import nn
from selector import Selector, P

PRICE=.01


def tensors(log):
    # Primary route and its single-step switch. Convert to [inside, outside].
    a=torch.tensor(log['path'])
    r=torch.arange(len(a))[:,None]
    t=torch.arange(6)[None,:]
    def unpack(k):
        v=torch.tensor(log[k])
        return torch.stack([v[r,t,a],v[r,t,1-a]],2)
    return SimpleNamespace(x=torch.tensor(log['x0']),l=torch.tensor(log['l0']),
                           X=unpack('X'),L=unpack('L'),a=a)


def trajectories(d):
    # One copy of each trajectory per question distribution. Only the
    # public target inputs change. Practice targets use held-out label losses.
    r=torch.arange(len(d.x))[:,None]
    t=torch.arange(6)[None,:]
    X=torch.cat((d.x[:,None],d.X[r,t,d.a]),1)
    L=torch.cat((d.l[:,None],d.L[r,t,d.a]),1)
    def add_q(x):
        z=x.repeat(3,*([1]*(x.ndim-1)))
        z[...,0]=torch.arange(3).repeat_interleave(len(x)).reshape(-1,*([1]*(x.ndim-2)))*.5
        return z
    def sides(y):
        return torch.cat([y[...,0],y.mean(-1),y[...,1]])
    return add_q(X),sides(L),add_q(d.X),sides(d.L)


def branch_values(net,x,u):
    # Batched evaluation of both alternatives after the SAME history.
    z,h=net(x)
    state=net.gru(((x-net.mu)/net.sd).clamp(-5,5))[0][:,:-1]
    h=state[:,:,None].expand(-1,-1,2,-1).reshape(1,-1,state.shape[-1]).contiguous()
    after=net(u.reshape(-1,1,u.shape[-1]),h)[0].reshape(*u.shape[:-1],-1)
    return z,after


def revision(x,l,u,v,seed,steps=260):
    torch.manual_seed(seed)
    m=Selector(x)
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    for _ in range(steps):
        i=torch.randint(len(x),(72,))
        z,f=branch_values(m,x[i],u[i])
        def loss(logit,y):
            d=y-y.mean(-1,keepdim=True)
            return nn.functional.smooth_l1_loss(logit,-10*d,beta=.4)+((logit*3).softmax(-1)*d).sum(-1).mean()
        cost=loss(z,l[i])+loss(f,v[i])
        opt.zero_grad()
        cost.backward()
        nn.utils.clip_grad_norm_(m.parameters(),2.)
        opt.step()
    return m.eval()


class Values(Selector):
    def __init__(self,x):
        super().__init__(x)
        self.read[-1]=nn.Linear(32,2)


def train(log,seed=211,blind=False,reader=None,rounds=6):
    x,l,u,v=trajectories(tensors(log))
    if reader is None:
        reader=revision(x,l,u,v,seed)
    with torch.no_grad():
        z,f=branch_values(reader,x,u)
        chosen=lambda val,p:val.gather(-1,p.argmax(-1,keepdim=True)).squeeze(-1)
        now=chosen(l,z)[:,:-1]
        then=chosen(v,f)
        reward=now[...,None]-then-PRICE
    if blind:
        x[...,0]=.5
        u[...,0]=.5
    torch.manual_seed(seed+3)
    net=Values(x)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    # Fitted Bellman iteration. A value of zero is available by stopping.
    # The purchase reward is the increment in held-out deployment quality.
    for depth in range(rounds):
        with torch.no_grad():
            future=torch.zeros_like(reward)
            if depth:
                future=branch_values(net,x,u)[1].amax(-1).clamp(0,5)/10
                future[:,-1]=0
            target=(reward+future)*10
        for j in range(65):
            i=torch.randint(len(x),(96,))
            pred=net(x[i,:-1])[0]
            loss=nn.functional.mse_loss(pred,target[i])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
    return Investigator(reader,net.eval())


class Investigator:
    def __init__(self,reader,values):
        self.reader=reader
        self.values=values

    def step(self,s,features,h,policy,t,budget,live):
        if h is None:
            h=(None,None,torch.zeros_like(s.b.k))
        scores,m=self.reader(features[:,None],h[0])
        mode=scores[:,0].argmax(-1)
        if policy=='cv':
            mode=features[:,11:16].argmax(1)
        if policy=='pool':
            z=s.logit
            idx=torch.stack((z[:,0],z[:,1:-1].logsumexp(1),z[:,-1]),1).argmax(1)
            mode=torch.where(idx==2,4,idx)
        ctx=features.clone()
        if policy=='blind':
            ctx[:,0]=.5
        if policy=='cross':
            ctx[:,0]=1-ctx[:,0]
        values,k=self.values(ctx[:,None],h[1])
        value,action=values[:,0].max(-1)
        if policy!='forced':
            action=torch.where(value>0,action,-1)
        if policy in ('overlap','cv','pool'):
            action=(s.out>=.5).long()
        if policy=='fixed':
            action=torch.ones_like(mode)
        if policy=='stop':
            action=torch.full_like(mode,-1)
        # Freeze the choice of recipients that already stopped before their
        # batch peers, even if there are trailing masked state updates.
        mode=torch.where(live,mode,h[2])
        return mode,action,(m,k,mode)
