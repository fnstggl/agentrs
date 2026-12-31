"""Exploratory additional cohort with early focus on a single style pair."""
import numpy as np
from . import host,buy,port,grade,search,service
from .compile import emit
from .records import FIRST,archive,canonical,digest,measure,total,eligible,require


def stimulus(g):
    r=np.random.default_rng([33098,g])
    i,j=map(int,r.choice(28,2,replace=False))
    words=[[8*i,8*j+7]*3 for _ in range(30)]
    extra=[buy.law(*map(int,r.choice(28,2,replace=False)))for j in range(8)]
    return port.OPEN+words,extra


def purchase(g,k):
    neutral,extra=stimulus(g)
    reply=host.meter(host.device(g,k),host.noise(g))
    tapes={}
    def tail(words,i):
        y=[]
        for j,w in enumerate(words,i):
            port.order(j,w)
            y.append(reply(w,j))
        return y
    def store(name,x,y,c,orders):
        port.check(x,y)
        tapes[name]=dict(x=x,y=y,sha=digest(canonical([x,y])),orders=orders,
                         moves=orders*20,replies=orders*6,cost=c,ok=eligible(c))
    x=neutral[:16]
    y,c=measure(tail,x,0)
    store('start',x,y,c,16)
    y2,c=measure(tail,neutral[16:24],16)
    store('truncate',neutral[:24],y+y2,c,8)
    for name,a in (('real',extra),('neutral',neutral[-8:])):
        y3,c=measure(tail,a,24)
        store(name,neutral[:24]+a,y+y2+y3,c,8)
    zero=dict(wall=0.,cpu=0.,kib=0)
    store('repeat',x+x,y+y,zero,0)
    return tapes


def fit(x,y,old=None,mode='whole'):
    if mode=='rival':
        s,w=service.beam(x,y,False)
    else:
        s,w=search.solve(x,y,80,3072,1)if mode=='whole' else search.solve(x,y)
    work=dict(search=w,input=digest(canonical([x,y])),offer=s)
    if old:
        a,b=[service.errors(v,x,y)for v in (old,s)]
        work.update(prior=old,losses=[a,b],retained=min(a)<=min(b))
        if work['retained']:
            s=old
    return emit(s),work


def unit(g,k):
    tapes=purchase(g,k)
    goals=host.goals(g,k)
    arms={}
    for name,tag in (('start','start'),('frozen','real'),('reopen','real'),
                     ('fresh','real'),('rival','real'),('repeat','repeat'),
                     ('truncate','truncate'),('neutral','neutral')):
        t=tapes[tag]
        x,y=t['x'],t['y']
        if name=='frozen':
            body=arms['start']['body']
            cost=dict(cpu=0.,wall=0.,kib=0)
            w=dict(input=t['sha'])
        else:
            old=arms['start']['body']['s'] if name in ('reopen','repeat','truncate','neutral')else None
            (body,w),cost=measure(fit,x,y,old,name if name in ('start','rival')else 'whole')
        score=grade.one(t,dict(body,cost=cost),len(x),goals)
        arms[name]=dict(body=body,work=w,charge=cost,score=score,source=tag)
    require(arms['fresh']['body']['s']==arms['reopen']['work']['offer'],'comparable')
    t=tapes['real']
    y=t['y'][:24]+[[1-v for v in u]for u in t['y'][24:]]
    (mut,wm),cm=measure(fit,t['x'],y,arms['start']['body']['s'])
    require(wm['input']!=arms['reopen']['work']['input'],'tail')
    d=host.device(g,k)
    truth=np.asarray([host.answer(d,w)for w in t['x']])
    a=arms['start']
    z=grade.bits(a['body']['raw'],t['x'])
    if a['score']['head']:
        z=1-z
    first=int(next((j for j,u in enumerate(z!=truth) if u.any()),-1))
    return dict(g=g,k=k,tapes=tapes,arms=arms,first=first,late=first>=24,
                mutation=dict(body=mut,work=wm,charge=cm))


if __name__=='__main__':
    archive('focused',unit,start=FIRST+3000)
