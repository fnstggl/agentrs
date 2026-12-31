"""Pass the executable rate choices of five unbound input slots. No fitted head."""
from copy import deepcopy
from . import host,buy,diagnose as d
from .records import archive,FIRST,measure,total,eligible,read,require
from .compile import emit


def strip(s):
    return bytes(s[1][0][5:]) if s[0]>=2 else b''


def rebind(s,msg):
    require(len(msg) in (0,5) and all(1<=a<=3 for a in msg),'unbound rates')
    t=deepcopy(s)
    if msg and t[0]>=2:
        t[1][3][5:]=list(msg[-1:]+msg[:-1])
    return t


def recipient(g,k):
    orig,a,_=host.device(g,k)
    s,u,b=host.device(g+1000,k)
    if k in host.RULES[:2]:
        return s,u,b
    return rebind(s,strip(orig)),(-abs(u) if a>0 else abs(u)),b


def collect(h,reply):
    x,_=buy.schedule(h,'plain')
    y,events=[],[]
    for j,w in enumerate(x[:16]):
        events.append(buy.forecast(w,y))
        y.append(reply(w,j))
    return d.tape(x[:16],y,events,16)


def attach(point,msg,x,y,guard):
    other=rebind(point,msg)
    paid=d.loss([point,other],x,y)
    skip=bool(guard and paid[1]>paid[0]+1.e-7)
    return emit(point if skip else other),dict(skip=skip,paid=paid.tolist(),size=len(msg))


def unit(g,k,t,r,z):
    def donor(j):
        v=r[j,k]['arms']['joint-learning']
        a=z[j,k]['arms']['joint-learning']['16']
        require(v['sha']==a['artifact'],'donor')
        w,c=measure(strip,v['s'])
        return w,dict(artifact=v['sha'],buy=t[j,k]['cost'],fit=v['cost'],head=a['fee'],
                      stripping=c,bytes=len(w))
    h=g-FIRST
    good,source=donor(g)
    bad,false=donor(FIRST+(h+1)%8)
    device=recipient(g,k)
    goals=[(x,[host.answer(device,w)for w in x])for x,_ in host.goals(g+1000,k)]
    q,cost=measure(collect,h,host.meter(device,host.noise(g+1000)))
    tape=dict(q,cost=cost,ok=eligible(cost))
    x,y=tape['x'],tape['y']
    (body,work),price=measure(d.bank,h,x,y)
    out={}
    for name,msg in [('absent',b''),('intact',good),('deleted',b''),('wrong',good[::-1]),
                     ('misleading',bad),('restored',good)]:
        for guard in ((False,True) if name in ('intact','wrong','misleading') else (False,)):
            (v,w),c=measure(attach,body,msg,x,y,guard)
            key=name+('-guard' if guard else '')
            out[key]=d.bill(tape,v,total(price,c),w,goals)
    for i,j in [('absent','deleted'),('intact','restored')]:
        require(out[i]['body']==out[j]['body'] and out[i]['score']['q']==out[j]['score']['q'],'restore')
    return dict(g=g,k=k,tape=tape,source=source,false=false,work=work,price=price,arms=out)


if __name__=='__main__':
    t,r,z=[read(m+'-active') for m in ('buy','last','grade-last')]
    archive('reuse',lambda g,k:unit(g,k,t,r,z))
