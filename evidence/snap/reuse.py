"""Rebind a two-argument same-owner adjustment, without a geometry or a head."""
import struct
from . import buy,diagnose as d,host
from .records import archive,read,FIRST,measure,total,eligible,digest,require
from .compile import emit


def strip(s):
    return struct.pack('bb',-s[1],0)


def bind(s,payload):
    if not payload:
        return emit(s)
    require(type(payload) is bytes and len(payload)==2,'packet')
    a,b=struct.unpack('bb',payload)
    require(-16<=a<=0 and b==0,'slot')
    return emit(s if s[0] else [0,-a,s[2]])


def collect(i,reply):
    x=buy.schedule(i,'plain')[0][:16]
    y,events=[],[]
    score=0
    for j,w in enumerate(x):
        z=[int(q%16>=8)for q in w]
        events.append(dict(forecast=[u^int(score<0)for u in z]))
        y.append(reply(w,j))
        score+=sum(1 if u==v else -1 for u,v in zip(z,y[j],strict=True))
    return d.tape(x,y,events,16)


def unit(g,k,t,r,z):
    h=g-FIRST
    def donor(rule):
        v=r[g,rule]['arms']['protected']
        a=z[g,rule]['arms']['protected']['16']
        require(v['sha']==a['artifact']==digest(v['raw'].encode()) and a['ok'],'origin')
        msg,c=measure(strip,v['s'])
        return msg,dict(k=rule,bytes=len(msg),strip=c,fit=v['cost'],head=a['fee'],
                        artifact=v['sha'],buy=t[g,rule]['cost'])
    good,source=donor(k)
    bad,misleading=donor({'Nearest':'Capture','Capture':'Nearest'}.get(k,k))
    wrong=struct.pack('bb',-16-struct.unpack('bb',good)[0],0)
    goals=host.goals(g+1000,k)
    q,c=measure(collect,h+1000,host.meter(host.device(g+1000,k),host.noise(g+1000)))
    receipt=dict(q,cost=c,ok=eligible(c))
    (body,work,_),fee=measure(d.issue,h,q['x'],q['y'])
    out={}
    for m,msg in [('absent',b''),('intact',good),('deleted',b''),('wrong',wrong),
                  ('misleading',bad),('restored',good)]:
        v,p=measure(bind,body['s'],msg)
        out[m]=d.bill(receipt,v,total(fee,p),dict(packet=msg.hex()),goals)
    for a,b in (('absent','deleted'),('intact','restored')):
        require(out[a]['body']==out[b]['body'] and all(out[a]['score'][key]==out[b]['score'][key]
                for key in ('head','features','q')),'restored')
    return dict(g=g,k=k,tape=receipt,source=source,misleading=misleading,fee=fee,work=work,arms=out)


if __name__=='__main__':
    t,r,z=[read(m+'-rival')for m in ('buy','project','grade-project')]
    archive('reuse',lambda g,k:unit(g,k,t,r,z))
