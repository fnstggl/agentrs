"""Shared-weight proposal forecasts learned from aggregate measurements.

No outcome of an individual unit, scorer or latent binding is an input.
Parallel inference for panels receiving the same words.
"""
import numpy as np
import torch
from torch import nn
from .mixture import check,signals,NOISE,TRIPLES

N=len(TRIPLES)
C=8*(N-8)/(N-1)/N


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32)


def conditions(history,y):
    """Batch of normalized replies y over the same tape. Include all three laws."""
    static=np.ones(len(y),bool)
    table={}
    for j,w in enumerate(history):
        first=table.setdefault(w[-1],j)
        static&=y[:,j]==y[:,first]
    args=[]
    logits=[]
    for j,x in enumerate(signals(history)):
        mu=x.mean(axis=1)
        centered=x-mu[:,None]
        cov=centered@centered.T*(C*N/x.shape[1])+np.eye(len(history))*NOISE
        inv=np.linalg.inv(cov)
        innovations=y-8*mu
        z=inv@centered
        score=innovations@z
        leverage=(centered*z).sum(axis=0)
        args.append((x,z,score,leverage))
        q=-.5*((innovations@inv*innovations).sum(axis=1)+np.linalg.slogdet(cov)[1])
        if j<2:
            q[~static]=-np.inf
        logits.append(q)
    logits=np.stack(logits,axis=1)
    p=np.exp(logits-logits.max(axis=1,keepdims=True))
    return args,p/p.sum(axis=1,keepdims=True)


class Updater(nn.Module):
    """Competing candidate signals share the same update, with no index parameters."""
    def __init__(self,width=16,rounds=3):
        super().__init__()
        self.encode=nn.Linear(6,width)
        self.step=nn.Linear(width+2,width)
        self.logit=nn.Linear(width,1)
        self.rounds=rounds

    def forward(self,args,y):
        x,z,score,lever=map(tensor,args)
        mean=x.mean(0)
        corr=(y-y.mean(1,keepdim=True))@x
        prior=score-.5*lever
        base=torch.stack([score/4,lever.expand_as(score)/10,prior/6,
                          mean.expand_as(score),corr/8,
                          (mean*(1-mean)).expand_as(score)],dim=2)
        latent=self.encode(base)
        state=torch.tanh(latent)
        for t in range(self.rounds):
            if t and self.rounds>1:
                residual=(y-weight@x.T)@z
                pair=torch.cat((state,(residual/4).unsqueeze(-1),
                                (weight*100).clamp(max=5).unsqueeze(-1)),dim=2)
                state=torch.tanh(latent+self.step(pair))
            logits=self.logit(state).squeeze(-1)
            weight=8*torch.softmax(logits,dim=-1)
        return weight


def predict(net,history,y,query):
    """Apply the updater to the highest-probability nonlinear hypothesis.
    Retain the ordinary calibrated linear forecast on the remaining mass.
    """
    args,prob=conditions(history,y)
    chosen=prob.argmax(axis=1)
    out=torch.zeros((len(y),len(query)))
    for j,test in enumerate(signals(query)):
        conf=tensor(prob[:,j,None])
        n=test.shape[1]
        baseline=tensor((8+C*N*args[j][2])/n)
        active=np.flatnonzero(chosen==j)
        if j>0 and len(active)>0 and net is not None:
            group=active.tolist()
            x,z,score,lever=args[j]
            w=net((x,z,score[active],lever),tensor(y[active]))
            baseline=baseline.index_copy(0,torch.tensor(group),w)
        out=out+conf*(baseline@tensor(test).T)
    return out


def init(mode):
    check(mode in ('live','shuffled','single'))
    torch.manual_seed(481902)
    torch.use_deterministic_algorithms(True)
    return Updater(rounds=1 if mode=='single' else 3)
