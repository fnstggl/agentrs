"""Matched live training forks. Derivative of a two-option expected return.
The replay control pays and consumes time but receives the unchanged observation.
"""
from copy import deepcopy
from dataclasses import dataclass,replace
import numpy as np
from .judge import grade
from .schema import Step,Decision,require
from .worlds.bench import STOP,READ,HOME


@dataclass(frozen=True)
class Credit:
    actions:tuple
    returns:tuple
    loss:float
    grad:float
    common:int


def replay_step(box,a):
    v=box.observe()
    c=v.prices[v.legal.index(a)]
    box.left-=1
    live=box.left and a!=STOP
    # Replay the last visible frame. Never reveal a new lamp.
    box.view=replace(v,remaining=box.left,legal=v.legal if live else (),
                     prices=v.prices if live else ())
    return box.view,c


def intervene(brain,v,d,a):
    if hasattr(brain,'last') and isinstance(brain.last,np.ndarray):
        brain.last=np.eye(len(v.legal),dtype=np.float32)[[v.legal.index(a)]]
    return Decision(a,d.forecasts)


def branch_loss(box,brain,action,logit,meter,score=grade,payoff=lambda x,seq:x):
    """Begin before choose(). All RNGs must belong to the cloned objects.
    Binary logit means buy versus stop. Replay is a diagnostic counterfactual.
    """
    require(action!=STOP and action in box.observe().legal and np.isfinite(logit))
    records=[]
    for forced,replay in ((action,False),(STOP,False),(action,True)):
        b,p=deepcopy((box,brain))
        seq=[]
        cost=0
        while b.observe().legal:
            v=b.observe()
            d,_=p.choose(v)
            if not seq:
                d=intervene(p,v,d,forced)
            d.check(v)
            a=d.command
            post,c=replay_step(b,a) if replay else b.step(a)
            p.update(Step(v,d,post,c,not post.legal))
            seq.append(a)
            cost+=c
            meter.add('training',calls=1,steps=1,fees=c,replays=int(replay),
                      readings=int(a==READ and not replay),resets=int(a==HOME))
        t=p.export(b.observe())
        b.commit(t)
        meter.add('training',fits=1,calls=1,stored=len(bytes(t)))
        records.append((tuple(seq),t,cost,dict(b.cases())))
    shared=set.intersection(*(set(q) for _,_,_,q in records))
    require(shared and all(len({q[x] for _,_,_,q in records})==1 for x in shared))
    ret=tuple(payoff(score(t,[(x,q[x]) for x in sorted(shared)]),seq)-c/1000
              for seq,t,c,q in records)
    prob=float(.5+.5*np.tanh(logit/2))
    d=ret[0]-ret[1]
    return Credit(tuple(x[0] for x in records),ret,-ret[1]-prob*d,-prob*(1-prob)*d,len(shared))
