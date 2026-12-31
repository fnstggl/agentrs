"""Second receiver cohort. Keep the zero-style anchor in all sent groups."""
import numpy as np
from . import grade,host,search,buy,port,service
from .records import canonical,digest,measure,total,require,eligible,read,FIRST,archive
from .compile import emit

ARMS=('absent','deleted','intact','restored','wrong','misleading','guard','guard-misleading')


def receiver(g,k):
    s,f=host.device(g,k)
    if s[0]<2:
        return host.device(g+4000,k)[0],1-f
    first=sorted((i+5)%28 for i in s[2][0])
    r=np.random.default_rng([33097,g+3000])
    rest=[int(a)for a in r.permutation(28)if a not in first]
    return [s[0],0,sorted([first]+[sorted(rest[i:i+7])for i in (0,7,14)])],1-f


def strip(s):
    return bytes(s[2][0] if s[0]>=2 else [255]*7)


def packet(msg,name):
    if name in ('absent','deleted'):
        return b''
    if msg[0]==255:
        return msg
    d=1 if name=='wrong'else (13 if 'misleading'in name else 0)
    require(msg[0]==0,'anchor')
    return bytes([0]+sorted(1+(a-1+d)%27 for a in msg[1:]))


def rebind(s,msg):
    if not msg or msg==bytes([255]*7) or s[0]<2:
        return s
    require(len(msg)==7 and list(msg)==sorted(set(msg))and max(msg)<28,'packet')
    ages=sorted((a+5)%28 for a in msg)
    target=next(v for v in s[2]if 5 in v)
    swap=dict(zip(sorted(set(ages)-set(target)),sorted(set(target)-set(ages)),strict=True))
    q=sorted(ages if v==target else sorted(swap.get(a,a)for a in v)for v in s[2])
    h=[s[0],0,q]
    port.valid(h)
    return h


def checked_fit(x,y):
    port.check(x,y)
    v,w=search.solve(x,y)
    return dict(s=v,work=w,input=digest(canonical([x,y])))


def choose(x,y,q,short,msg,name):
    w=dict(full=q['input'],short=short['input'])
    install=bool(msg)
    if name.startswith('guard'):
        spec=short['s']
        opts=[spec,rebind(spec,msg)]
        losses=[]
        for s in opts:
            fit=service.errors(s,x[:10],y[:10])
            sign=int(fit[1]<fit[0])
            test=service.errors(s,x[10:],y[10:])
            losses.append(test[sign])
        install=losses[1]+2<=losses[0]
        w.update(losses=losses,options=opts)
    s=q['s']
    out=rebind(s,msg)if install else s
    return emit(out),dict(w,install=install,changed=s!=out)


def unit(g,k,t,v,a):
    fresh=g+4000
    msg,fee=measure(strip,v['s'])
    d=receiver(g,k)
    ask=host.meter(d,host.noise(fresh))
    def sample():
        x,y,log=[],[],[]
        balance=0
        for j,u in enumerate(buy.schedule(fresh-FIRST,'pairs')[0][:16]):
            z=buy.default(u)
            log.append(dict(before=digest(canonical([x,y,u])),forecast=[i^int(balance<0)for i in z]))
            y.append(ask(u,j))
            x.append(u)
            balance+=sum(1 if a==b else -1 for a,b in zip(z,y[-1],strict=True))
        return dict(x=x,y=y,events=log,sha=digest(canonical([x,y])),moves=320,replies=96)
    tape,c=measure(sample)
    tape.update(cost=c,ok=eligible(c))
    x,y=tape['x'],tape['y']
    short,cs=measure(checked_fit,x[:10],y[:10])
    q,cq=measure(checked_fit,x,y)
    goals=[(u,[host.answer(d,w)for w in u])for u in host.paths(fresh)]
    arms={}
    for name in ARMS:
        data,send=measure(packet,msg,name)
        (b,w),fit=measure(choose,x,y,q,short,data,name)
        charge=total(send,fit,cq,*([cs]if name.startswith('guard')else []))
        score=grade.one(tape,dict(b,cost=charge),16,goals)
        arms[name]=dict(body=b,work=w,charge=charge,score=score,message=data.hex(),send=send,fit=fit)
    for l,r in (('absent','deleted'),('intact','restored')):
        require(arms[l]['body']==arms[r]['body'] and arms[l]['score']['features']==arms[r]['score']['features'],
                'restoration')
    return dict(g=fresh,k=k,tape=tape,short=dict(short,cost=cs),full=dict(q,cost=cq),
                source=dict(parent=v['sha'],message=msg.hex(),buy=t['cost'],fit=v['cost'],
                            head=a['fee'],strip=fee),arms=arms)


if __name__=='__main__':
    tt,ss,aa=[read(p+'-rival')for p in ('buy','alt','grade-alt')]
    def make(f,k):
        key=f-4000,k
        return unit(f-4000,k,tt[key],ss[key]['arms']['rival'],aa[key]['arms']['rival']['16'])
    archive('plausible',make,start=FIRST+4000)
