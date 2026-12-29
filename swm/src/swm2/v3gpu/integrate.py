"""A learner can export uncertainty about its own feature graph.

Readouts are fitted from scratch on the acquired evidence. Only graph
descriptions and combination coefficients transfer. All candidate fits
must be charged even when the resulting probability is near zero.
"""
from dataclasses import dataclass

import torch
from torch import nn
from . import plastic as P, routes as RT


@dataclass
class Distribution:
    graph: RT.Routed
    params: list


def combine(lp,params):
    log_weights,temperature=params
    scaled=(lp*temperature[...,None,None]).log_softmax(-1)
    return torch.logsumexp(scaled+log_weights[...,None,None],1)


class Mixer(nn.Module):
    def __init__(self,blind=False,calibrate=True):
        super().__init__()
        self.blind=blind
        self.calibrate=calibrate
        self.local=nn.Sequential(nn.Linear(21,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.final=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,2))

    def forward(self,x):
        if self.blind:
            # A fixed practice-trained mixture given candidate category,
            # region, sample size and class count. Graph generation still
            # uses observations. No forecast error enters this selector.
            x=torch.cat([x[:,:,:12]*0,x[:,:,12:]],2)
        position=torch.linspace(0,1,x.size(1),device=x.device)[None,:,None].expand(x.size(0),-1,-1)
        h=self.local(torch.cat([x,position],2))
        a,b=self.final(torch.cat([h,h.mean(1,keepdim=True).expand_as(h),
                                h.amax(1,keepdim=True).expand_as(h)],2)).unbind(2)
        return a.log_softmax(1),(.35+2.65*torch.sigmoid(b) if self.calibrate else torch.ones_like(b))

    def finish(self,s,graphs):
        graph=RT.induce(s,graphs)
        parts=RT.candidates(graph,s.b,s.x,s.y,s.on,s.x[:,:1])
        return Distribution(graph,[self(f) for f,_ in parts])


def deploy(art,env,judge=None):
    b=env.inputs
    parts=RT.candidates(art.graph,b,env._x,env._y,env._on,b.asked)
    vals=[combine(p,params) for (_,p),params in zip(parts,art.params)]
    pred=torch.where(P.outside(b,b.asked)[...,None],vals[1],vals[0])
    if judge is None:
        return pred
    return -pred.clamp_min(-9.21034).gather(-1,judge[...,None]).squeeze(-1)
