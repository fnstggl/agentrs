"""A directed two-row message. No mode, display, other connections or scores."""
from . import host,grade,reserve
from .compile import emit
from .records import (FIRST,archive,read,measure,total,eligible,canonical,digest,require)


def strip(s):
    mode,rows=s
    if not mode:
        return b''
    return b''.join(bytes([a]+sorted([b,c]) if mode==3 else sorted([a,b,c]))
                    for a,b,c in rows[:2])


def wrong(buf):
    return bytes(t if t<2 else 2+(t-1)%10 for t in buf)


def rotate(i):
    return (i+5)%12


def receive(buf,items,x,y):
    require(len(buf) in (0,6),'message')
    out=[]
    for mode,rows in items:
        graph=rows.copy()
        if mode and buf:
            for i in (0,1):
                graph[rotate(i)]=list(map(rotate,buf[3*i:3*i+3]))
        out.append([mode,graph])
    errors=reserve.errors(out,x,y)
    j=int(errors.argmin())
    return emit(out[j]),dict(selected=j,minimum=int(errors[j]),bank=digest(canonical(out)),
                              costs=errors.tolist())


def recipient(g,k):
    original=host.device(g,k)
    rows,law,c=host.device(g+1000,k)
    if rows:
        rows[:2]=original[0][:2]
        mixed=[None]*12
        for i,r in enumerate(rows):
            mixed[rotate(i)]=list(map(rotate,r))
        return mixed,law,1-original[2]
    return rows,law,c


def unit(g,k,t,f,z):
    d=recipient(g,k)
    goals=[(x,[host.answer(d,w,n) for w in x])for n,(x,y) in
           zip((3,5),host.goals(g+1000,k),strict=True)]
    v,b=measure(lambda:reserve.record(d,reserve.fixed(g+1000)[:16]))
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
    for arm,m in [('intact',buf),('deleted',b''),('wrong',wrong(buf)),('misleading',other),
                  ('absent',b''),('restored',buf)]:
        (body,log),cost=measure(receive,m,items,x,y)
        amount=total(fit,cost)
        r=grade.one(tape,dict(body,cost=amount),16,goals)
        result[arm]=dict(body=body,work=log,binding=cost,charge=amount,message=m.hex(),score=r)
    for a,c in [('deleted','absent'),('intact','restored')]:
        require(result[a]['body']==result[c]['body'] and
                result[a]['score']['prediction']==result[c]['score']['prediction'],'reinsert')
    return dict(g=g,k=k,tape=tape,source=source,other=false,proposals=work,
                fit=fit,goals=digest(canonical(goals)),arms=result)


if __name__=='__main__':
    t,f,z=[read(label+'-balanced') for label in ('buy','base','grade-base')]
    archive('reuse',lambda g,k:unit(g,k,t,f,z))
