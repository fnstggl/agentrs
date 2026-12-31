"""Shared weight proposer and single-executable export, given a paid prefix."""
import numpy as np
import torch
from lab.allot_rule import emit
from lab.allot import build
from lab.allot_normal import integer
from work.route import digest,require
from .evidence import rules,encode,signs
from .inverse import static
from .train import restore,token

CONFIG = {
    'live':('trained',10000,'trained'),
    'early':('trained',100,'trained'),
    'middle':('trained',1000,'trained'),
    'initial':('initial',10000,'trained'),
    'once':('once',10000,'trained'),
    'scramble':('rotate',10000,'trained'),
    'vote':('vote',10000,'trained'),
    'wrong_rules':('trained',10000,'rotated'),
    'constant':('trained',10000,'flat'),
    'no_practice':('initial',10000,'flat'),
}


def compile_model(m):
    if m['kind']=='induced':
        return emit(m['rule'],m['v'],m['edit'])
    return build(m['kind'],m['v'])


def proposal(model,n,ids,p):
    net = restore('trained' if model in ('vote','initial') else model,n,
                  0 if model in ('vote','initial') else 8)
    with torch.no_grad():
        path = net(torch.from_numpy(signs(ids))[None],torch.from_numpy(p)[None],
                   1 if model in ('vote','once') else 4,model=='vote')[:,0].numpy()
    return integer(path[-1]),dict(params=token(net),directions=path.tolist())


def make(x,y):
    if x[:2]!=[[[],[]],[[0],[0]]] or len(y)!=len(x) or len(x) not in (16,32):
        raise ValueError('prefix')
    steady = static(x,y)
    limit = 1.5 if len(x)==16 else 2.5
    protect = next((name for name in ('base','static') if steady[name][2]<=limit),None)
    evidence,models,details,paths = {},{},{},{}
    for name,(model,n,method) in CONFIG.items():
        pair = rules(n,method)
        if method not in evidence:
            codes,mass,info = encode(x,y,pair)
            evidence[method] = (pair,codes,mass,info)
            details[method] = dict(**info,sha=digest(codes.tobytes()+mass.tobytes()),rules=pair)
        bank,codes,mass,info = evidence[method]
        require(bank==pair,'changed equation')
        selected = int(np.argmax(info['mass']))
        v,trace = proposal(model,n,codes,mass[selected])
        paths[name] = dict(**trace,rule=selected,v=v)
        if protect:
            k,v,_ = steady[protect]
            models[name] = dict(kind=k,v=v)
        else:
            models[name] = dict(kind='induced',rule=bank[selected],v=v,edit='none')
    for label in ('cut','sham','restore'):
        m = models['live'].copy()
        if m['kind']=='induced' and label!='restore':
            m['edit'] = label
        models[label] = m
    bill = dict(static=steady,guard=protect,evidence=details,paths=paths,
                messages=sum(len(v['directions'])*3*(len(y)-1) for v in paths.values()),
                produced=len(models))
    return models,bill
