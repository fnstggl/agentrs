"""Resolve ambiguity after an eight-order delay, with matched old-data controls."""
from copy import deepcopy
import numpy as np
from . import diagnose as d,port,host,grade
from .records import archive,read,measure,eligible,require,total,canonical,digest
from .review import hub as h,rival
from .compile import emit


def collect(start,ask,stop,active):
    x,y,events=deepcopy((start['x'],start['y'],start['events']))
    post=d.star(x,y)
    post.consume(x,y)
    for j in range(len(x),stop):
        if active:
            w,note=post.design()
        else:
            w=h.OPEN[1+(j-16)%12].copy()
            spec,mass=post.release()
            pred=post.a*h.simulated(spec,[w])[0]+post.b
            note=dict(forecast=pred.tolist(),peak=mass)
        port.order(j,w)
        events.append(note)
        x.append(w)
        y.append(ask(w,j))
        post.consume([w],y[-1:])
    return d.tape(x,y,events,len(x))


def warm(x,y,old):
    # Same three passes as fresh with the initial meter from the previous graph.
    post=d.star(x,y)
    z=h.simulated(old,x[:16])
    a,b=h.sensor_fit(z,y[:16],np.sign(post.a))
    initial=[a,b]
    log=[]
    for _ in range(3):
        star=h.Posterior(post.p,post.roots,a,b)
        star.consume(x,y)
        spec,mass=star.release()
        z=h.simulated(spec,x)
        a,b=h.sensor_fit(z,y,np.sign(a))
        log.append(dict(peak=mass,mode=spec[0],loss=float(np.square(z*a+b-y).sum())))
    return spec,dict(initial=initial,passes=log,steps=3*star.steps)


def issue(x,y,old,mode):
    port.check(x,y)
    w={}
    if mode=='frozen':
        spec=old
    elif mode in ('start','fresh'):
        spec,w=h.solve(x,y)
    elif mode=='beam':
        spec,w=rival.solve(x,y)
    else:
        require(mode in ('reopen','repeat','neutral','truncate'),'comparison')
        spec,w=warm(x,y,old)
    w.update(input=digest(canonical([x,y])),orders=len(x))
    return emit(spec),w


def unit(g,k):
    j=g+2000
    device=host.device(j,k)
    goals=host.goals(j,k)
    ask=host.meter(device,host.noise(j))
    def purchase(costs,fn,*args):
        q,c=measure(fn,*args)
        fee=total(*costs,c)
        return dict(q,cost=fee,ok=eligible(fee),increment=c)
    a=purchase([],d.partial,ask)
    b=purchase([a['cost']],collect,a,ask,24,False)
    r=purchase([b['cost']],collect,b,ask,32,True)
    n=purchase([b['cost']],collect,b,ask,32,False)
    repeat=d.tape(a['x']*2,a['y']*2,a['events']*2,16)
    tapes=dict(start=a,truncate=b,real=r,neutral=n,repeat=dict(repeat,cost=a['cost'],ok=a['ok']))
    out={}
    old=None
    for mode in ('start','reopen','frozen','fresh','beam','repeat','neutral','truncate'):
        key=mode if mode in tapes else 'real'
        t=tapes[key]
        (v,w),c=measure(issue,t['x'],t['y'],old,mode)
        if mode=='start':
            old=v['s']
        if mode=='frozen':
            require(v['raw']==out['start']['body']['raw'],'lock')
        if mode in ('fresh','beam','start'):
            prev=()
        else:
            prev=(out['start']['cumulative'],)
        out[mode]=dict(d.bill(t,v,c,w,goals,previous=prev),source=key)
    x=r['x']
    prior=grade.counts(out['start']['body']['raw'],x)
    truth=np.array([[q for q,_,_ in host.evolve(device[0],w)]for w in x])
    revised=grade.counts(out['reopen']['body']['raw'],x)
    changed=np.argwhere(prior!=truth)
    first=changed[0].tolist() if len(changed) else None
    return dict(g=g,k=k,tapes=tapes,arms=out,first=first,
                late=bool(first and first[0]>=24),
                revealed=int((prior[24:]!=truth[24:]).sum()),
                remaining=int((revised[24:]!=truth[24:]).sum()))


if __name__=='__main__':
    archive('late',unit)
