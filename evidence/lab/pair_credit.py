"""Estimate the utility of completing interacting edits from their individual effects.

The input has an arbitrary set of proposals. Each carries a sequence of
counterfactual single-edit forecast deltas on observed actions. Neither
a class label, an untried pair forecast nor a future utility enters forward.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .graph import check


@dataclass
class Changes:
    evidence:np.ndarray     # tapes x steps, measured minus current
    delta:np.ndarray        # edits x tapes x steps, proposed minus current
    signature:np.ndarray    # edits x dataflow descriptors
    pairs:np.ndarray        # admissible pairs x 2
    connection:np.ndarray   # symmetric relations for each pair

    def context(self):
        """Permutation invariance over reset tapes. Keep individual time lags."""
        y=self.evidence.astype(np.float32)
        x=self.delta.astype(np.float32)
        m,b,t=x.shape
        check(y.shape==(b,t) and self.signature.shape[0]==m)
        check(self.pairs.shape==(len(self.connection),2))
        check(self.pairs.dtype.kind in 'ui' and self.pairs.min()>=0 and self.pairs.max()<m)
        normal=max(1.,float(np.sqrt((y*y).mean())))
        r=y[None]/normal
        d=x/normal
        e=r-d
        def all_rows(u):
            return np.broadcast_to(u,(m,b,t))
        # Per-time mean over independent resets. No batch normalization
        # across episodes or future scores. Moments summarize paid effects.
        single=np.stack([all_rows((r*r).mean(1,keepdims=True)).mean(1),
                (r*d).mean(1),(d*d).mean(1),(abs(e)-abs(r)).mean(1),
                (d!=0).mean(1),((e==0)*1.-(r==0)).mean(1),
                (e>0).mean(1)-(e<0).mean(1)],axis=-1)
        meta=np.column_stack([self.signature,np.full(m,np.log(normal)),np.full(m,np.log(b))])
        p,q=self.pairs.T
        # Only products of single responses. All nonlinear joint effects
        # must be predicted before the pair itself is executed.
        dots=d.reshape(m,-1)
        cross=dots@dots.T/(b*t)
        strength=np.diag(cross)
        cov=(d*r).mean((1,2))
        shared=cross[p,q]
        linear=2*(cov[p]+cov[q])-strength[p]-strength[q]-2*shared
        side=np.column_stack([self.connection,shared,linear,
                shared/np.sqrt(1.e-6+strength[p]*strength[q])])
        return (single.astype('f'),meta.astype('f'),self.pairs.astype(np.int64),
                side.astype('f'))


def credit(current,singles,both,pairs):
    # Utility is higher for better predictions. Compare matched branches on
    # the same purchased tapes with the same fresh readout allowance.
    a=np.asarray(singles)-current
    jump=np.asarray(both)-current
    effect=jump-a[pairs].sum(-1)
    return tuple(np.asarray(x,np.float32) for x in (a,effect,jump))


def pack(contexts):
    return tuple(torch.as_tensor(np.stack(group)) for group in zip(*contexts,strict=True))


class PairValue(nn.Module):
    """Shared temporal recurrence, set context and symmetric conditional interaction."""
    def __init__(self,structure,relations,width=64,steps=2):
        super().__init__()
        self.steps=steps
        self.start=nn.Sequential(nn.Linear(structure,width),nn.Tanh())
        self.fold=nn.GRU(7,width,batch_first=True)
        self.key=nn.Linear(width,width,bias=False)
        self.value=nn.Linear(width,width)
        self.query=nn.Linear(width,width,bias=False)
        self.update=nn.GRUCell(width,width)
        self.gain=nn.Linear(width,1)
        self.joint=nn.Sequential(nn.Linear(width*2+relations,width),nn.SiLU(),
                                 nn.Linear(width,1))

    def forward(self,tape,structure,pairs,relation,interaction=True):
        b,m,t,_=tape.shape
        initial=self.start(structure).reshape(1,b*m,-1)
        _,h=self.fold(tape.reshape(b*m,t,-1),initial)
        h=h.reshape(b,m,-1)
        for _ in range(self.steps):
            weights=torch.softmax((self.query(h)@self.key(h).transpose(1,2))/h.size(-1)**.5,-1)
            message=weights@self.value(h)
            h=self.update(message.flatten(0,1),h.flatten(0,1)).reshape(b,m,-1)
        alone=self.gain(h).squeeze(-1)
        idx=torch.arange(b)[:,None]
        p,q=pairs.unbind(-1)
        x,y=h[idx,p],h[idx,q]
        inputs=torch.cat([x+y,x*y,relation],-1)
        synergy=self.joint(inputs).squeeze(-1)
        total=alone[idx,p]+alone[idx,q]
        if interaction:
            total=total+synergy
        return alone,synergy,total

    def loss(self,context,target):
        single,synergy,total=self(*context)
        a,i,g=target
        # Scale per comparison only for the listwise term. Equal returns
        # imply a uniform target, and the additive ablation remains testable.
        def distribution(v):
            return F.log_softmax(v/.25,-1)
        rank=F.kl_div(distribution(total),distribution(g),log_target=True,reduction='batchmean')
        return (F.smooth_l1_loss(single,a)+F.smooth_l1_loss(synergy,i)+
                F.smooth_l1_loss(total,g)+.1*rank)
