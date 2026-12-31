"""Successive decisions with explicit retained bytes and recovery charges."""
import json
import numpy as np
from . import host,port,grade,diagnose as d,judgment as j,search,train
from .records import read,archive,measure,digest,canonical,FIRST,require
from .compile import emit

STEPS=(16,20,24,32)
MODES=('fresh','retained','cache','increment','ordinary','fast','final')


def tag(x,y):
    return digest(canonical([x,y]))


def loss(bank,x,y):
    return (search.simulate(bank,x)!=y).sum((1,2))


def retained(h,x,y,bank,raw,allowed):
    # Only existing hypotheses are eligible for a cache hit.
    err=np.minimum(raw,4*len(x)-raw)
    energy=err-4*(bank[:,0]>0)
    order=np.argsort(energy,kind='stable')
    shift=energy[order]-energy.min()
    selected=bank[order]
    u=search.paths()
    sign=(2*raw[order]>4*len(x)).astype('u1')
    z=search.simulate(selected,u).reshape(len(bank),-1)^sign[:,None]
    def soft(t):
        v=np.exp(-shift/t)
        return v/v.sum()
    r=soft(.95)
    mode=(selected[:,1]>0).astype(float)
    w=np.stack([r,soft(.34),np.full(len(r),1/len(r)),r*mode,r*(1-mode)])@z
    p=float(r@mode)
    w[3]/=max(1.e-10,p)
    w[4]/=max(1.e-10,1.-p)
    stats=np.vstack([w,z[0]])
    f,o,_=j.features(np.asarray(x)[None],np.asarray(y,'u1')[None],u[None],stats[None],np.array([p]))
    score=j.predict(f,o,train.load(h)[:1])[0]
    _,a=j.rank(z,score)
    ix=int(order[np.where(allowed[order],a[:,0],-np.inf).argmax()])
    return ix,digest(a.tobytes())


def issue(h,x,y,mode,state):
    port.check(x,y)
    require(mode in MODES and len(x)in STEPS,'request')
    reason='start'
    pick=0
    check=None
    old_n=0
    if state:
        m=json.loads(state)
        n=m['n']
        require(mode in ('cache','increment','retained','fast')and n<len(x) and
                m['prefix']==tag(x[:n],y[:n]),'cache')
        bank=np.array(m['bank'],'i4')
        old_n=len(bank)
        raw=np.array(m['raw'])+loss(bank,x[n:],y[n:])
        err=np.minimum(raw,4*len(x)-raw)
        allowed=err<=.09*4*len(x)
        reason='rebuild'
        if allowed.any():
            reason='reuse'
            if mode=='retained':
                pick,check=retained(h,x,y,bank,raw,allowed)
            else:
                pick=int(err.argmin())
            body=emit(search.unpack(bank[pick]))
    data=b''
    if reason!='reuse':
        if mode in ('fast','ordinary'):
            s,_=search.solve(x,y)
            body=emit(s)
            bank=search.pack(s)[None]
        else:
            body,_,bank=d.issue(h,x,y)
            first=search.pack(body['s'])
            if mode in ('increment','retained'):
                bank=np.vstack([first,bank[np.any(bank!=first,axis=1)]])
            else:
                bank=first[None]
        if mode not in ('fresh','ordinary','final'):
            raw=loss(bank,x,y)
    if mode not in ('fresh','ordinary','final'):
        data=canonical(dict(n=len(x),prefix=tag(x,y),bank=bank.tolist(),raw=raw.tolist()))
    return body,dict(reason=reason,prior=digest(state),memory=digest(data),bytes=len(data),
                     choice=pick,check=check,old=old_n),data


def unit(t,r,b):
    g,k=t['g'],t['k']
    goals=host.goals(g,k)
    out={}
    for mode in MODES:
        state=b''
        prev=()
        rows={}
        for n in ((32,) if mode=='final'else STEPS):
            (v,w,state),fee=measure(issue,g-FIRST,t['x'][:n],t['y'][:n],mode,state)
            if n in (16,32) and w['reason']!='reuse':
                source,name=(b,'consensus')if mode in ('fast','ordinary')else (r,'protected')
                ref=source['arms'][name+('-cold' if n==32 else '')]
                require(v['raw']==ref['raw'],'anchor')
            rows[n]=d.bill(t,v,fee,w,goals,n,prev)
            prev=(rows[n]['cumulative'],)
        out[mode]=rows
    return dict(g=g,k=k,sha=t['sha'],buy=t['cost'],arms=out)


if __name__=='__main__':
    t,r,b=[read(m+'-rival')for m in ('buy','project','base')]
    archive('service',lambda g,k:unit(t[g,k],r[g,k],b[g,k]))
