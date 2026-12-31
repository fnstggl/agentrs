"""Rebind an upper and a lower face, with and without a consistency check."""
from . import host,reserve,grade
from .compile import emit
from .records import (FIRST,archive,read,measure,total,eligible,canonical,digest,require)


def strip(s):
    m,r=s
    return bytes(r[0][3:6]+r[1][:3]) if m else b''


def wrong(w):
    return w[:3][::-1]+w[3:][::-1]


def rotate(i):
    return (i+2)%11+1


def patch(s,msg):
    m,r=s
    if not msg or not m:
        return s
    rows=[w.copy()for w in r]
    rows[rotate(1)-1][3:6]=list(msg[:3]) if m!=1 else [max(msg[:3])]*3
    rows[rotate(2)-1][:3]=list(msg[3:]) if m!=1 else [0]*3
    return [m,rows]


def receive(w,items,x,y,guard):
    require(len(w) in (0,6),'shape')
    forced=[patch(s,w)for s in items]
    costs=reserve.errors(forced,x,y)
    best=int(costs.argmin())
    baseline=reserve.errors(items,x,y) if guard else None
    reject=guard and costs[best]//10000>baseline.min()//10000
    chosen=int(baseline.argmin()) if reject else best
    v=emit((items if reject else forced)[chosen])
    return v,dict(reject=bool(reject),selected=chosen,force=best,costs=costs.tolist(),
                  absent=baseline.tolist() if guard else None,bank=digest(canonical(forced)))


def recipient(g,k):
    old,code=host.device(g,k)
    r,c=host.device(g+1000,k)
    if k not in host.RULES[:2]:
        r[1][3:6]=old[1][3:6]
        r[2][:3]=old[2][:3]
        c=(code+3)%5-2
    shifted=r.copy()
    for i in range(1,12):
        shifted[rotate(i)]=r[i]
    return shifted,c


def unit(g,k,t,f,z):
    d=recipient(g,k)
    goals=[(x,[host.answer(d,w)for w in x])for x,_ in host.goals(g+1000,k)]
    v,b=measure(reserve.collect,d,16)
    tape=dict(v,cost=b,ok=eligible(b))
    x,y=tape['x'],tape['y']
    (items,work),fit=measure(reserve.banks,x,y)
    def message(i):
        a=f[i]['arms']['minimum']
        s,h=measure(strip,a['s'])
        return s,dict(artifact=a['sha'],buy=t[i]['cost'],fit=a['cost'],
                      fee=z[i]['arms']['minimum']['16']['fee'],stripping=h,bytes=len(s))
    buf,source=message((g,k))
    other,false=message((FIRST+(g-FIRST+1)%8,k))
    result={}
    for arm,m in [('intact',buf),('deleted',b''),('wrong',wrong(buf)),
                  ('misleading',other),('absent',b''),('restored',buf)]:
        for guard in ([False,True] if arm in ('intact','wrong','misleading') else [False]):
            (body,log),cost=measure(receive,m,items,x,y,guard)
            amount=total(fit,cost)
            r=grade.one(tape,dict(body,cost=amount),16,goals)
            result[arm+('-guard' if guard else '')]=dict(body=body,work=log,binding=cost,
                         charge=amount,message=m.hex(),score=r)
    for a,c in [('deleted','absent'),('intact','restored')]:
        require(result[a]['body']==result[c]['body'] and
                result[a]['score']['prediction']==result[c]['score']['prediction'],'restore')
    return dict(g=g,k=k,tape=tape,source=source,other=false,proposals=work,
                fit=fit,goals=digest(canonical(goals)),arms=result)


if __name__=='__main__':
    t,f,z=[read(label+'-active') for label in ('buy','base','grade-base')]
    archive('reuse',lambda g,k:unit(g,k,t,f,z))
