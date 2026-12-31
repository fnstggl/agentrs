"""Repeated delivery of the conventional beam with and without a cache."""
import json
import numpy as np
from . import port,host,grade,search
from .review import rival
from .compile import emit
from .records import archive,read,canonical,digest,total,eligible,measure,require

STEPS=(16,20,24,32)
MODES=('fresh','fast','cache','narrow','increment','final')
SMALL=(2,4096,64)


def beam(x,y,fast):
    m,e,work=rival.fit(x,y,SMALL if fast else (4,49152,256))
    a,b=rival.checked(x,y)
    item,stats=rival.project(m,e,rival.weights(m,e),a,b)
    return rival.spec(item),dict(work,**stats,bank=digest(m.tobytes()))


def errors(s,x,y):
    v=search.simulate(search.pack(s)[None],x)[0]
    return [int((v!=y).sum()),int((1-v!=y).sum())]


def update(mode,x,y,state):
    port.check(x,y)
    require(mode in MODES,'mode')
    work=dict(old=digest(state),seen=len(x),action='initial')
    fast=mode in ('fast','narrow')
    keep=mode in ('cache','narrow','increment')
    increment=mode=='increment'
    s=None
    if state:
        prev=json.loads(state)
        old=prev['s']
        n=prev.get('n',0)
        err=errors(old,x[n:],y[n:])
        count=[i+j for i,j in zip(prev.get('err',[0,0]),err,strict=True)]
        work.update(checked=len(x)-n,old_errors=count,action='refresh')
        if 20*min(count)<=3*6*len(x):
            s=old
            work['action']='reuse'
    if s is None:
        s,work['beam']=beam(x,y,fast)
        if increment:
            count=errors(s,x,y)
            work['recount']=len(x)
    after=b''
    if keep:
        after=canonical(dict(s=s,n=len(x),err=count)if increment else dict(s=s))
    body=emit(s)
    work.update(new=digest(after),bytes=len(after),input=digest(canonical([x,y])))
    return body,work,after


def unit(t):
    g,k=t['g'],t['k']
    goals=host.goals(g,k)
    arms={}
    for mode in MODES:
        after=b''
        bills=[]
        rows={}
        for n in ((32,) if mode=='final'else STEPS):
            (body,w,after),fee=measure(update,mode,t['x'][:n],t['y'][:n],after)
            score=grade.one(t,dict(body,cost=fee),n,goals)
            bills.extend((fee,score['fee']))
            running=total(*bills)
            if running['cpu']>20 or running['kib']>512*1024:
                score.update(ok=False,q=0.)
            rows[n]=dict(body=body,work=w,charge=fee,score=score,cumulative=running)
        arms[mode]=rows
    return dict(g=g,k=k,sha=t['sha'],buy=t['cost'],arms=arms)


if __name__=='__main__':
    tapes=read('buy-rival')
    archive('service',lambda g,k:unit(tapes[g,k]))
