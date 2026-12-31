"""Transmit a six-slot predicate, erasing all original codes and private context."""
import numpy as np
from . import fit,port,buy,host,search,grade,guided
from .records import (FIRST,archive,measure,canonical,digest,read,require,total,eligible)

FIRST_NEW=FIRST+1000
ARMS=('empty','delete','intact','wrong','guard','guard-wrong','restore')


def pack(s):
    port.valid(s)
    return bytes(s[2][0])if s[0]>=2 else b''


def unpack(payload,binding,wrong=False):
    require(sorted(binding)==list(range(24)) and type(payload)is bytes,'slots')
    if not payload:
        return []
    slots=list(payload)
    require(slots==sorted(set(slots))and slots[0]==0 and slots[-1]<24 and len(slots)==6,'packet')
    if wrong:
        slots=[0]+[1+(i%23)for i in slots[1:]]
    return [binding[i]for i in slots]


def environment(g,k,misleading):
    r=np.random.default_rng([81384,g])
    binding=r.permutation(24).tolist()
    (m,b,groups),sign=host.device(g-1000,k)
    j=int(r.integers(1,24))
    if m>=2:
        same=set(groups[0])
        perm=r.permutation(24).tolist()
        z=perm if misleading else sorted(same)+[i for i in perm if i not in same]
        groups=sorted(sorted(binding[i]for i in z[t:t+6])for t in range(0,24,6))
    spec=[m,j if m==1 else 0,groups]
    port.valid(spec)
    return binding,(spec,-sign)


def goals(g,d):
    r=np.random.default_rng([81385,g])
    trials=[]
    for n,f in ((12,.15),(16,.55)):
        a=r.integers(24,size=(256,n))
        same=r.random(a.shape)<f
        for i in range(1,n):
            a[same[:,i],i]=a[same[:,i],i-1]
        x=(4*a+r.integers(3,size=a.shape)).tolist()
        trials.append((x,[host.answer(d,v)for v in x]))
    return trials


def purchase(binding,ask,stream):
    r=np.random.default_rng(stream)
    tags=np.r_[r.choice(np.arange(2,24,2),4,replace=False),
               r.choice(np.arange(1,24,2),4,replace=False)]
    menu=port.OPEN+[[1]*8]+[[4*binding[0]+3,4*binding[i]]*4 for i in tags]
    menu+=[buy.shaped(r.permutation(24),s)for s in ('pairs','dense','star','wide','pairs')]
    x,y,events=[],[],[]
    for j,w in enumerate(menu):
        port.order(j,w)
        events.append(dict(before=digest(canonical([x,y,w])),forecast=-8 if sum(y)<0 else 8,n=j))
        y.append(ask(w,j))
        x.append(w)
    return dict(x=x,y=y,events=events,moves=416,orders=16,stream=stream)


def applicable(keys,x,y):
    q=[]
    for w,p in zip(x[3:11],y[3:11],strict=True):
        match=int(w[1]//4 in keys)
        if abs(p)in (4,8):
            q.append([match,int(abs(p)==4)])
    return bool(q and set(a for a,_ in q)=={0,1} and all(a==b for a,b in q)),q


def bind(h,x,y,payload,binding,arm):
    require(arm in ARMS,'arm')
    port.check(x,y)
    keys=unpack(payload,binding,'wrong'in arm)
    allow,q=applicable(keys,x,y)
    active=bool(keys and arm!='delete'and ('guard'not in arm or allow))
    value,clock,w=guided.propose(h,x,y,10000,False,2)
    if active:
        flags=np.isin(np.arange(24),keys)
        inside=flags[:,None]&flags[None,:]
        outside=flags[:,None]^flags[None,:]
        value=np.where(inside,4096,np.where(outside,-4096,value)).astype('i4')
        np.fill_diagonal(value,0)
    bank,t,j=search.simple_bank(x,y)
    work=[0]*4
    if 100*int(t[j])>16*len(y):
        a,e,work=guided.draw(x,y,value,48,1536,False,74018)
        bank,t=np.vstack([bank,a]),np.r_[t,e]
    return guided.score(bank,t,dict(w,work=work,crosswalk=digest(bytes(binding)),
          payload=payload.hex(),active=active,checks=q,errors=t.tolist(),bound=keys,
          proposals=bank.tobytes().hex(),bias=digest(value.tobytes()),
          ticks=int(np.size(x)*(len(bank)+work[0]-work[1]))))


def receiver(g,k,misleading,payload):
    binding,world=environment(g,k,misleading)
    tape,c=measure(purchase,binding,host.meter(world,host.noise(g)),[81387,g-FIRST_NEW])
    x,y=tape['x'],tape['y']
    prefix=digest(canonical([x,y]))
    paths=goals(g,world)
    t=dict(tape,cost=c,ok=eligible(c))
    out={}
    for arm in ARMS:
        packet=b''if arm=='empty'else payload
        (s,w),fee=measure(bind,g-FIRST_NEW,x,y,packet,binding,arm)
        v=fit.package(s,w,fee,prefix)
        out[arm]=dict(program=v,mark=grade.one(t,v,16,paths))
    for l,r in [('empty','delete'),('intact','restore')]:
        for a in ['raw','sha']:
            require(out[l]['program'][a]==out[r]['program'][a],'restore packet')
        for a in ['head','hits','features']:
            require(out[l]['mark'][a]==out[r]['mark'][a],'restore predictions')
    return dict(arms=out,purchase=t,binding=binding,goals=digest(canonical(paths)))


def unit(g,k,sender,receipt):
    payload,c=measure(pack,sender['s'])
    cases={a:receiver(g,k,a=='misleading',payload)for a in ('aligned','misleading')}
    return dict(g=g,k=k,sender=sender['sha'],discovery=sender['cost'],acquisition=receipt['cost'],
                transfer=c,bytes=len(payload),packet=payload.hex(),cases=cases)


if __name__=='__main__':
    send=read('guided-rival')
    buys=read('buy-rival')
    def run(g,k):
        z=send[g-1000,k]['arms']['guide']
        return unit(g,k,z,buys[g-1000,k])
    archive('reuse',run,start=FIRST_NEW)
