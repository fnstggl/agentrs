"""Construct exactly one candidate per practice condition from the visible prefix."""
from functools import lru_cache
import sys
import numpy as np
import torch
from lab.condition import execute
from .train import load
from .induce import nearest,evidence,simulate
from .records import FIRST,measure,digest,canonical,require,archive,read
from .release import emit,expand
from .solve import total
from .port import history

VARIANTS=dict(init=('live',0),hundred=('live',100),thousand=('live',1000),
              live=('live',10000),shift=('shift',10000),repeat=('repeat',10000))
EDITS=('history','format','interaction','sham','restore')


@lru_cache(1)
def models(g):
    return {name:measure(load,g,*cfg) for name,cfg in VARIANTS.items()}


def infer(net,x,y):
    a=torch.tensor([x])
    b=torch.tensor([y])
    with torch.no_grad():
        data=evidence(a,b)
        z=net(data)
        w=nearest(z).int().reshape(18,3).tolist()
        predicted=nearest(32*simulate(z,a))[0].numpy().astype(np.int8)
    return w,dict(features=digest(data.numpy().tobytes()),unrounded=digest(z.numpy().tobytes()),
                  active=[sum(r[j]!=0 for r in w) for j in range(3)],forecast=digest(predicted.tobytes()))


def edit(m,w):
    if m=='history':
        return [[a,0,0] for a,_,_ in w],1
    if m=='format':
        return [w[i-i%2] for i in range(len(w))],1
    if m=='interaction':
        return [[a,b,0] for a,b,c in w],1
    if m=='sham':
        return [[-a,b,c] for a,b,c in w],-1
    require(m=='restore','edit')
    return w,1


def fit(x,y,prior):
    history(x,y,len(x))
    arms={}
    notes={}
    for key,((net,h),load_fee) in prior.items():
        (w,info),fee=measure(infer,net,x,y)
        v,c=measure(emit,w)
        arm=dict(v,fit=fee,load=load_fee,release=c,cost=total(load_fee,fee,c))
        z=execute(expand(arm['raw']),x)
        require(digest(z.astype(np.int8).tobytes())==info['forecast'],'export arithmetic')
        notes[key]=dict(info,parameters=h)
        arms[key]=arm
    source=arms['live']
    for m in EDITS:
        (w,scale),c=measure(edit,m,source['weights'])
        v,bill=measure(emit,w,scale)
        arms[m]=dict(v,fit=source['fit'],load=source['load'],change=c,release=bill,
                     cost=total(c,bill,source['fit'],source['load']))
    require(arms['restore']['sha']==source['sha'],'repair')
    return arms,dict(prefix=digest(canonical([x,y])),log=notes)


def unit(t,group):
    x,y=t['x'],t['y']
    require(digest(canonical([x,y]))==t['sha'],'tape')
    prior=models(group)
    logs,arms={},{}
    for n,tag in ((16,''),(32,'-cold')):
        (v,log),c=measure(fit,x[:n],y[:n],prior)
        logs[str(n)]=dict(log,all=c)
        arms.update({m+tag:z for m,z in v.items()})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],logs=logs,arms=arms)


def stable(t):
    return digest(canonical([{m:v['sha'] for m,v in t['arms'].items()},
         {n:{k:p for k,p in a.items() if k!='all'} for n,a in t['logs'].items()},t['sha']]))


def replay(t,group,ref):
    v,c=measure(unit,t,group)
    require(stable(v)==stable(ref),'reconstruction')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],seal=stable(v),cost=c,actions=0)


if __name__=='__main__':
    for b in sys.argv[1:]:
        if b.startswith('again-'):
            tapes,fits=read('tapes-'+b[6:]),read('learn-'+b[6:])
            archive('learn-'+b,lambda g,k:replay(tapes[g,k],g-FIRST,fits[g,k]))
        else:
            tapes=read('tapes-'+b)
            archive('learn-'+b,lambda g,k:unit(tapes[g,k],g-FIRST))
