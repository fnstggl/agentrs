"""Reopen, suppress or change the last sixteen orders from the same point."""
from copy import deepcopy
import numpy as np
from . import host,buy,port,grade,diagnose as d
from .records import archive,FIRST,measure,total,eligible,require
from .review import alt
from .compile import emit


def orders(h):
    r=np.random.default_rng([740793,h])
    x=deepcopy(port.OPEN)+r.integers(7*1024,size=(14,6)).tolist()
    late=r.integers(8192,size=(8,6))
    late[:,::3]=7*1024+late[:,::3]%1024
    return x+[port.OPEN[0].copy() for _ in range(8)]+late.tolist()


def collect(x,reply,key):
    y,events=[],[]
    if key=='neutral':
        x=x[:16]+[port.OPEN[0].copy() for _ in range(16)]
    if key in ('replay','repeat'):
        x=x[:16]*2
    if key=='suppress':
        x=x[:24]
    if key=='opening':
        x=x[:16]
    for i,w in enumerate(x):
        events.append(buy.forecast(w,y))
        y.append(y[i-16].copy() if key=='replay' and i>=16 else reply(w,i))
    return d.tape(x,y,events,16 if key=='replay' else len(x))


def first(z,q):
    bad=np.flatnonzero(np.any(z!=q,axis=1))
    return int(bad[0])+1 if len(bad) else None


def other(x,y):
    point,w=alt.solve(x,y)
    return emit(point),w


def unit(g,k):
    h=g-FIRST
    device=host.device(g+2000,k)
    goals=host.goals(g+2000,k)
    reply=host.meter(device,host.noise(g+2000))
    tapes={}
    for name in ('opening','true','repeat','neutral','replay','suppress'):
        t,b=measure(lambda:collect(orders(h),reply,name))
        if name!='opening':
            require(all(t[field][:16]==tapes['opening'][field] for field in ('x','y','events')),'start')
        tapes[name]=dict(t,cost=b,ok=eligible(b))
    start=tapes['opening']
    (body,w),fit=measure(d.choose,h,start['x'],start['y'])
    opening=d.bill(start,body,fit,w,goals)
    real=tapes['true']
    x=real['x']
    clean=grade.counts(emit(device[0])['raw'],x)
    inc=grade.counts(body['raw'],x)
    twin=deepcopy(device[0])
    if twin[0]>1:
        twin[1][7][:5]=[1-j if j in (0,1) else j for j in twin[1][7][:5]]
    onset=first(clean,grade.counts(emit(twin)['raw'],x))
    require(onset is None or onset>24,'hidden intervention')
    arms={}
    for name in ('true','repeat','neutral','replay','suppress','frozen','fresh','alt'):
        t=tapes.get(name,real)
        if name=='frozen':
            v,c=measure(emit,body['s'])
            require(v==body,'frozen graph')
            w={}
        elif name=='alt':
            (v,w),c=measure(other,t['x'],t['y'])
        elif name=='fresh':
            # Genuine independent rerun without the checkpoint comparison.
            (v,w),c=measure(d.choose,h,t['x'],t['y'])
            require(v['s']==arms['true']['work']['candidate'],'cold reproducibility')
        else:
            (v,w),c=measure(d.choose,h,t['x'],t['y'],body['s'])
        arms[name]=d.bill(t,v,c,w,goals,previous=(opening['cumulative'],))
    return dict(g=g,k=k,tapes=tapes,opening=opening,arms=arms,first=first(clean,inc),twin=onset)


if __name__=='__main__':
    archive('late',unit)
