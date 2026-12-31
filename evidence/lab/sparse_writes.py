"""Broadcast explicit submissions to independently selected destination cells."""
import math
import numpy as np
from bookflow.compile import Emitter
from .infix import TABLE,PAIRS,check
from .prefill import build as original,OBSERVED,NEUTRAL
from .bindings import unpack,fields,run_mode
from .select_writes import scores
from .link_credit import scores as earlier


def empty(shift=0):
    return [shift,[0]*21,[0]*21]


def validate(model):
    check(type(model) is list and len(model)==3)
    shift,laws,masks = model
    check(type(shift) is int and 0<=shift<7)
    check(type(laws) is type(masks) is list and len(laws)==len(masks)==21)
    check(all(type(v) is int and 0<=v<=1 for v in laws))
    check(all(type(m) is int and 0<=m<2**21 for m in masks))
    check(not shift or not any(masks))


def membership(model):
    validate(model)
    return ((np.asarray(model[2])[None,:]>>np.arange(21)[:,None])&1).astype(bool)


def encode(edge,law):
    check(edge.shape==(21,21) and law.shape==(21,))
    mask = (1<<np.arange(21))@edge.astype(int)
    return [0,law.astype(int).tolist(),mask.tolist()]


def build(model):
    validate(model)
    shift,laws,masks = model
    if not any(masks):
        return original(['flat',shift,[],[]])
    e = Emitter()
    t = e.node('input')
    score = e.cell()
    cells = e.bank([0]*21)
    op = e.gather(t,[7]*7+[k%7 for k in range(21) for _ in range(7)]+[k%7 for k in range(21)])
    amount = e.gather(t,[c%7 for c in range(154)]+[0]*21)
    read = e.gather(t,[0]*154+list(range(21)))
    recall = e.eq(e.gather(t,[0]*154+[1]*21),e.literal(1))
    operand = e.choose(recall,e.load(cells,read),amount)
    for law,mask,c in zip(laws,masks,cells,strict=True):
        prior = e.read(c)
        if mask:
            route = e.gather(t,[0]*7+[(mask>>u)&1 for u in range(21) for _ in range(7)]+[0]*21)
            new = e.gather(e.add(prior,amount),[min(j,6) for j in range(13)]) if law else amount
            evolved = e.choose(e.eq(route,e.literal(1)),new,prior)
        else:
            evolved = prior
        e.write(c,evolved)
    addr = e.add(e.node('affine',op,49,0),e.add(e.node('affine',e.read(score),7,0),operand))
    result = e.gather(addr,PAIRS)
    e.write(score,result)
    return e.finish(result)


def dispatch(x,y):
    _,shift,_,_,read,_,target = unpack(x,y)
    fit = np.array_equal(target,TABLE[(read+shift)%7,NEUTRAL[read%7],0])
    check(not shift or fit)
    return empty(shift) if fit else None


def conservative(x,y,net=None):
    _,_,*items = unpack(x,y)
    keys,values,read,fresh,target = items
    data = fields(*items)
    viable = ~((data[...,4]>0).any((1,2))|((data[...,2]>0)&(data[...,3]>0)).any((1,2)))
    check(viable.any())
    if net is None:
        edge = (data[viable,:,:,2]>0).all(0)
    else:
        edge = earlier(net,x,y)[0][0]>math.log(6.)
    active = edge[keys,read[:,None]]&fresh
    losses = np.zeros((2,21),dtype=int)
    for total in range(2):
        z = OBSERVED[read%7,run_mode(total,active,values)]
        np.add.at(losses[total],read,np.abs(z-target))
    losses[~viable] = 10**6
    return encode(edge,losses.argmin(0)),dict(viable=viable.tolist(),losses=losses.tolist())


def learned(net,x,y):
    edge,law = scores(net,x,y)
    return encode(edge>0,law>0),[edge,law]
