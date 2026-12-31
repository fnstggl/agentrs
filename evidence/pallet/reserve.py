"""Rerun the conventional bank at service prefixes and on the late cohort."""
import json,sys
import numpy as np
from . import host,buy,grade,search,active,port
from .compile import emit
from .records import (FIRST,measure,archive,total,read,require,eligible,canonical,digest)


def banks(x,y):
    u,v,base,w=search.start(x,y)
    if w['direct']:
        return [[0,[]]],w
    a,ms,hits,gap,logs=search.pool(u,v,32,16)
    items=[[m,q[1:].tolist()] for m,q in zip(ms,a,strict=True)]
    return items,dict(w,runs=logs)


def errors(items,x,y):
    # Fewer than 10,000 units of total absolute deviation over any legal tape.
    # Encode the original lexicographic order with one integer.
    u,v,_,w=search.start(x,y)
    rows=np.array([[port.BASE]+(r if m else [port.BASE]*11) for m,r in items])
    gap=np.abs(search.simulate(rows,u)-v)
    return (10000*(gap!=0)+gap).sum((1,2))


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


def collect(d,n):
    x,y,events=[],[],[]
    for w in port.OPEN+buy.edges():
        events.append(buy.forecast(w,y[0][0]-4 if y else 0))
        y.append(host.answer(d,w))
        x.append(w.copy())
    while len(x)<n:
        w,event=active.decide(x,y)
        event['before']=digest(canonical([x,y,w]))
        events.append(event)
        y.append(host.answer(d,w))
        x.append(w.copy())
    port.check(x,y)
    return dict(x=x,y=y,events=events,sha=digest(canonical([x,y])),moves=n*8,
                resets=n,reads=n,replies=n*6,placements=n*6,fields=n*18)


def finish(d,t,key):
    x,y=t['x'][:16],t['y'][:16]
    more={'true':[port.OPEN[0]]*8+t['x'][16:],'repeat':x,'neutral':[port.OPEN[0]]*16}[key]
    x=x+more
    y=y+[host.answer(d,w) for w in (more[:8] if key=='true' else more)]
    if key=='true':
        y+=t['y'][16:]
    port.check(x,y)
    return dict(x=x,y=y,sha=digest(canonical([x,y])),moves=256,resets=32,reads=32,
                replies=192,placements=192,fields=576)


def late(g,k):
    d=host.device(g+2000,k)
    goals=host.goals(g+2000,k)
    initial,opening_buy=measure(collect,d,16)
    paths,bill=measure(collect,d,24)
    require(all(initial[h]==paths[h][:16] for h in ('x','y','events')),'common start')
    t={}
    for key in ('true','repeat','neutral'):
        v,b=measure(finish,d,paths if key=='true' else initial,key)
        fee=total(bill if key=='true' else opening_buy,b)
        t[key]=dict(v,cost=fee,ok=eligible(fee))
    real=t['true']
    x=real['x']
    opening,buf=call(real,16,b'','increment',goals,[])
    start=opening['body']
    probe,c=measure(grade.counts,start['raw'],x)
    hits=np.flatnonzero(np.any(probe+opening['score']['head']!=real['y'],axis=1))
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
    return dict(g=g,k=k,tapes=t,opening=opening,events=paths['events'],first=int(hits[0])+1 if hits.size else None,
                assessment=c,arms=arms)


if __name__=='__main__':
    if 'service' in sys.argv:
        t,z=[read(h+'-active') for h in ('buy','base')]
        archive('service',lambda g,k:service(t[g,k],z[g,k]))
    if 'late' in sys.argv:
        archive('late',late)
