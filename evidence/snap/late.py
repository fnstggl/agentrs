"""A late change from repeated points to paths, compared on the same seed."""
import numpy as np
from . import host,port,diagnose as d,grade,search
from .records import FIRST,canonical,digest,archive,measure,total,eligible,require
from .compile import emit
from .review import solver


def schedule(index):
    r=np.random.default_rng([45375,index])
    x=[w.copy() for w in port.OPEN]+[[q]*4 for q in r.integers(256,size=14).tolist()]
    x.extend(x[2:10])
    neutral=x[2:10]
    return x+r.integers(256,size=(8,4)).tolist(),x+neutral


def collect(x,ask,old=None):
    m=len(old['x'])if old else 0
    y=old['y'].copy() if old else []
    events=old['events'].copy() if old else []
    balance=0
    for j,w in enumerate(x):
        port.order(j,w)
        z=[int(q%16>=8)for q in w]
        if j>=m:
            events.append(dict(forecast=[u^int(balance<0)for u in z]))
            y.append(ask(w,j))
        balance+=sum(1 if u==v else -1 for u,v in zip(z,y[j],strict=True))
    return d.tape(x,y,events,len(x))


def warm(h,x,y,old):
    body,work,_=d.issue(h,x,y)
    paid=[d.loss(s,x,y)for s in (old,body['s'])]
    keep=paid[0]<=paid[1]
    work.update(candidate=body['s'],kept=keep,errors=paid)
    return emit(old) if keep else body,work


def issue(h,x,y,old,mode):
    port.check(x,y)
    if mode=='frozen':
        body,w=emit(old),{}
    elif mode in ('start','fresh','vote'):
        body,w,_=d.issue(h,x,y,'vote' if mode=='vote' else 'protected')
    elif mode in ('peak','projection'):
        s,w=solver.solve(x,y)
        body=emit(s if mode=='projection' else w['peak'])
    elif mode=='whole':
        s,w=search.solve(x,y,48,1536,1,True)
        body=emit(s)
    else:
        require(mode in ('reopen','repeat','truncate','neutral'),'mode')
        body,w=warm(h,x,y,old)
    return body,dict(w,input=digest(canonical([x,y])))


def unit(g,k):
    h=g-FIRST
    device=host.device(g+2000,k)
    ask=host.meter(device,host.noise(g+2000))
    goals=host.goals(g+2000,k)
    x,blind=schedule(h)
    def purchase(words,old=None):
        q,c=measure(collect,words,ask,old)
        charge=c if old is None else total(old['cost'],c)
        return dict(q,cost=charge,ok=eligible(charge),increment=c)
    a=purchase(x[:16])
    b=purchase(x[:24],a)
    r=purchase(x,b)
    n=purchase(blind,b)
    z=d.tape(a['x']*2,a['y']*2,a['events']*2,16)
    tapes=dict(start=a,real=r,truncate=b,neutral=n,repeat=dict(z,cost=a['cost'],ok=a['ok']))
    out={}
    old=None
    for m in ('start','frozen','reopen','repeat','neutral','truncate','fresh','vote','whole','peak','projection'):
        key=m if m in tapes else 'real'
        t=tapes[key]
        (body,w),fee=measure(issue,h,t['x'],t['y'],old,m)
        if m=='start':
            old=body['s']
        if m=='frozen':
            require(body==out['start']['body'],'immutable')
        prev=() if m not in ('frozen','reopen','repeat','neutral','truncate') else (out['start']['cumulative'],)
        out[m]=dict(d.bill(t,body,fee,w,goals,previous=prev),source=key)
    # Examiner-only negative control. Corrupt the final block after it was paid.
    altered=r['y'][:24]+(1-np.asarray(r['y'][24:])).tolist()
    (v,w),c=measure(issue,h,x,altered,old,'reopen')
    before=out['reopen']['work']
    require(w['input']!=before['input'] and (w['errors']!=before['errors'] or
            w['proposals']!=before['proposals'] or w['features']!=before['features']),'omitted final orders')
    audit=dict(sha=v['sha'],input=w['input'],bank=w['proposals'],features=w['features'],
               cost=c,changed=v['sha']!=out['reopen']['body']['sha'])
    truth=np.asarray([host.answer(device,s)for s in x])
    prev=grade.bits(out['start']['body']['raw'],x)^out['start']['score']['head']
    diff=np.argwhere(prev!=truth)
    first=diff[0].tolist() if len(diff) else None
    return dict(g=g,k=k,tapes=tapes,arms=out,first=first,mutation=audit,
                late=bool(first and first[0]>=16),last=int((prev[24:]!=truth[24:]).sum()))


if __name__=='__main__':
    archive('late',unit)
