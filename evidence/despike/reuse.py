"""Receiver binds one grouping, with optional evidence against the proposed edit."""
import numpy as np
from . import port,host,grade,buy,search
from .compile import emit
from .records import (FIRST,read,archive,measure,total,canonical,digest,
                      require,eligible)

ARMS=('absent','deleted','intact','restored','wrong','misleading','always','always-misleading')


def receiver(g,k):
    parent,sign=host.device(g,k)
    fresh=g+1000
    if len(parent)==1:
        s=host.device(fresh,k)[0]
    else:
        first=sorted((d+7)%32 for d in parent[0])
        r=np.random.default_rng([91028,fresh])
        rest=[int(a)for a in r.permutation(32)if a not in first]
        n=len(first)
        s=sorted([first]+[sorted(rest[i:i+n])for i in range(0,15-n,n)])
    return s,1-sign


def strip(s):
    u=s[0]if len(s)>1 else []
    return bytes([len(u)]+u+[255]*(5-len(u)))


def packet(msg,name):
    if name in ('absent','deleted'):
        return b''
    if name=='wrong':
        d=1
    else:
        d=16 if 'misleading'in name else 0
    return bytes([msg[0]]+sorted((a+d)%32 for a in msg[1:]if a!=255)+[255]*(5-msg[0]))


def slot(s,i,ages):
    old=s[i]
    spare=iter(sorted(set(old)-set(ages)))
    other=sorted(set(sum(s,[])).intersection(ages)-set(old))
    remap={a:next(spare)for a in other}
    out=sorted(ages if j==i else sorted(remap.get(a,a)for a in u)for j,u in enumerate(s))
    port.valid(out)
    return out


def bind(x,y,msg,force):
    port.check(x,y)
    if msg:
        require(len(msg)==6 and msg[0]in (0,3,5)and
                msg[1+msg[0]:]==bytes([255]*(5-msg[0])),'packet')
    width=msg[0]if msg else 0
    ages=sorted((d+7)%32 for d in msg[1:1+width])
    require(ages==sorted(set(ages))and all(d<32 for d in msg[1:1+width]),'ages')
    local,loss,work=search.pool(x,y,force=True)
    loss[0]-=6
    j=int(loss.argmin())
    options=[slot(s,i,ages)for s in local if len(s[0])==width for i in range(len(s))]
    selected=local[j]
    choice=None
    errors=[]
    if options:
        z=search.simulate(options,port.windows(x))
        b=np.asarray(y).ravel()
        scores=np.minimum((z!=b).sum(1),(z!=7-b).sum(1))
        best=int(scores.argmin())
        if force or scores[best]+2<=loss[j]:
            choice=best
            selected=options[choice]
        errors=scores.tolist()
    return emit(selected),dict(work,local=local,first=j,ages=ages,options=digest(canonical(options)),
                        count=len(options),borrow=choice,losses=errors,force=force,
                        ticks=work['ticks']+4*len(x)*len(options))


def order(g,d):
    x=buy.schedule(g-FIRST,'cover')[0][:8]
    f=host.meter(d,host.noise(g))
    y=[f(w,j)for j,w in enumerate(x)]
    return dict(x=x,y=y,sha=digest(canonical([x,y])),moves=296,replies=32)


def unit(g,k,t,v,a):
    fresh=g+1000
    msg,fee=measure(strip,v['s'])
    d=receiver(g,k)
    tape,c=measure(order,fresh,d)
    tape.update(cost=c,ok=eligible(c))
    goals=[(u,[host.answer(d,w)for w in u])for u in host.paths(fresh)]
    arms={}
    for name in ARMS:
        data,send=measure(packet,msg,name)
        (b,w),fit=measure(bind,tape['x'],tape['y'],data,name.startswith('always'))
        charge=total(send,fit)
        score=grade.one(tape,dict(b,cost=charge),8,goals)
        arms[name]=dict(body=b,work=w,charge=charge,score=score,message=data.hex(),send=send)
    for l,r in (('absent','deleted'),('intact','restored')):
        require(arms[l]['body']==arms[r]['body'] and arms[l]['score']['features']==arms[r]['score']['features'],
                'restoration')
    return dict(g=fresh,k=k,tape=tape,source=dict(parent=v['sha'],message=msg.hex(),
            buy=t['cost'],fit=v['cost'],head=a['fee'],strip=fee),arms=arms)


if __name__=='__main__':
    tt,ss,aa=[read(p+'-cover')for p in ('buy','alt','grade-alt')]
    def make(f,k):
        key=f-1000,k
        return unit(f-1000,k,tt[key],ss[key]['arms']['rival'],aa[key]['arms']['rival']['16'])
    archive('reuse',make,start=FIRST+1000)
