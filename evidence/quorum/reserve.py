"""Rerun the conventional bank at service prefixes and on the late cohort."""
import json,sys
import numpy as np
from . import host,buy,grade,search
from .compile import emit
from .records import (FIRST,measure,archive,total,read,require,eligible,canonical,digest)


def banks(x,y):
    u,v,w=search.start(x,y)
    if not w['base']:
        return [[0,[]]],w
    a,err,p,work=search.pool(u,v,48,28)
    return [[0,[]]]+[search.select(a,i) for i in range(len(err))],dict(w,runs=work)


def errors(items,x,y):
    u,v,_=search.start(x,y)
    loss=np.zeros(len(items),int)
    for m in range(4):
        ids=[i for i,s in enumerate(items) if s[0]==m]
        if ids:
            pred=(search.simulate(m,np.asarray([items[i][1] for i in ids]),u,2)
                  if m else u[None])
            loss[ids]=np.bitwise_count(pred^v).sum((1,2))
    return loss


def release(x,y,prior,kind):
    h={}
    reason='first'
    items=[]
    if prior:
        items=json.loads(prior)
        if kind=='frozen':
            reason='freeze'
        else:
            require(kind in ('cache','increment'),'recall')
            e=errors(items,x,y)
            h.update(before=len(items),eliminated=int((e!=0).sum()),errors=e.tolist())
            items=[s for s,l in zip(items,e,strict=True) if l==0]
            reason='survive' if items else 'rebuild'
    if not items:
        items,w=banks(x,y)
        h.update(w)
    losses=errors(items,x,y)
    j=int(losses.argmin())
    s=items[j]
    z=emit(s)
    if kind in ('frozen','cache'):
        buf=canonical([s])
    elif kind=='increment':
        buf=canonical(items)
    else:
        require(kind=='fresh','method')
        buf=b''
    h.update(action=reason,index=j,minimum=int(losses[j]),bank=digest(canonical(items)),
             size=len(items),retained=len(buf),memory=digest(buf))
    return z,buf,h


def call(t,n,prev,m,goals,charges):
    (v,state,w),bill=measure(release,t['x'][:n],t['y'][:n],prev,m)
    mark=grade.one(t,dict(v,cost=bill),n,goals)
    amount=total(*charges,bill,mark['fee'])
    if not eligible(amount,20):
        mark.update(ok=False,q=0.)
    return dict(charge=bill,cumulative=amount,work=w,body=v,score=mark),state


def service(t,base):
    g,k=t['g'],t['k']
    goals=host.goals(g,k)
    out={}
    for m in ('fresh','cache','increment','frozen'):
        state=b''
        costs=[]
        data={}
        for n in (16,20,24,32):
            v,state=call(t,n,state,m,goals,costs)
            costs=[v['cumulative']]
            if n==16 or m=='frozen':
                require(v['body']['raw']==base['arms']['minimum']['raw'],'same start')
            if n==32 and m=='fresh':
                require(v['body']['raw']==base['arms']['minimum-cold']['raw'],'rebuild')
            data[str(n)]=v
        out[m]=data
    q,_=call(t,32,b'','fresh',goals,[])
    require(q['body']==out['fresh']['32']['body'],'final call')
    return dict(g=g,k=k,sha=t['sha'],steps=out,final=q)


def fixed(g):
    stream=buy.fixed(g-FIRST,'balanced',lambda w:w)
    return stream['x']


def record(d,x):
    y=[host.answer(d,w)for w in x]
    return dict(x=x,y=y,sha=digest(canonical([x,y])),moves=6*len(x),resets=len(x),
                replies=len(x),loads=2*len(x),pulses=2*len(x),fields=24*len(x))


def late(g,k):
    d=host.device(g+2000,k)
    goals=host.goals(g+2000,k)
    def schedule():
        x=fixed(g+2000)
        return x[:16]+[0]*8+x[16:24]
    x,a=measure(schedule)
    t={}
    for key,words in [('true',x),('repeat',x[:16]*2),('neutral',x[:16]+[0]*16)]:
        v,b=measure(record,d,words)
        fee=total(a,b)
        t[key]=dict(v,cost=fee,ok=eligible(fee))
        require(t[key]['y'][:16]==t['true']['y'][:16],'opening')
    real=t['true']
    opening,buf=call(real,16,b'','increment',goals,[])
    start=opening['body']
    probe,c=measure(grade.counts,start['raw'],x)
    hits=np.flatnonzero((probe^(4095*opening['score']['head']))!=real['y'])
    arms={}
    for m in ('true','fresh','frozen','repeat','neutral','suppress'):
        tape=t.get(m,real)
        state=buf
        kind='increment'
        if m=='frozen':
            state=canonical([start['s']])
            kind=m
        if m=='fresh':
            state=b''
            kind=m
        v,_=call(tape,24 if m=='suppress' else 32,state,kind,goals,[opening['cumulative']])
        arms[m]=v
    require(arms['frozen']['body']==start,'fixed')
    return dict(g=g,k=k,tapes=t,opening=opening,first=int(hits[0])+1 if hits.size else None,
                assessment=c,arms=arms)


if __name__=='__main__':
    if 'service' in sys.argv:
        t,z=[read(h+'-balanced') for h in ('buy','base')]
        archive('service',lambda g,k:service(t[g,k],z[g,k]))
    if 'late' in sys.argv:
        archive('late',late)
