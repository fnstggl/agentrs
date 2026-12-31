"""Rebind four direction and toggle pairs after removing all other donor content."""
from copy import deepcopy
from . import host,diagnose as d
from .records import archive,read,measure,eligible,require,digest,total
from .compile import emit
from .review import hub as h

SLOTS=(6,9,4,11)


def strip(s):
    return bytes((s[2] or [0]*12)[j]+2*(s[3] or [0]*12)[j] for j in range(4))


def flip(msg):
    return bytes(q^3 for q in msg)


def place(spec,msg,permitted=SLOTS):
    require(type(msg) is bytes and len(msg) in (0,4) and all(u<=3 for u in msg),'packet')
    s=deepcopy(spec)
    if msg:
        for key,b in zip(SLOTS,msg,strict=True):
            if key in permitted:
                if s[0]>=2:
                    s[2][key-1]=b&1
                if s[0]==3:
                    s[3][key-1]=b>>1
    return s


def recipient(g,k,bad):
    donor=host.device(g,k)[0]
    s,a,b=host.device(g+1000,k)
    source=strip(donor)
    return place(s,flip(source) if bad else source),a,b


def install(spec,x,y,packet):
    post=d.star(x,y)
    post.consume(x,y)
    slots=[j for j in SLOTS if j not in post.roots and post.visits[j]==1]
    s=place(spec,packet,slots)
    return emit(s),dict(slots=slots,packet=packet.hex(),size=len(packet))


def transfer(g,k,msg,bad):
    device=recipient(g,k,bad)
    goals=[(x,[host.answer(device,w)for w in x])for x,_ in host.goals(g+1000,k)]
    q,c=measure(d.partial,host.meter(device,host.noise(g+1000)))
    t=dict(q,cost=c,ok=eligible(c))
    x,y=t['x'],t['y']
    (spec,w),fee=measure(h.solve,x,y)
    out={}
    for m,v in [('absent',b''),('intact',msg),('deleted',b''),('wrong',flip(msg)),('restored',msg)]:
        (body,detail),charge=measure(install,spec,x,y,v)
        out[m]=d.bill(t,body,total(fee,charge),detail,goals)
    for a,b in [('absent','deleted'),('intact','restored')]:
        require(out[a]['body']==out[b]['body'] and all(
            out[a]['score'][q]==out[b]['score'][q] for q in ('features','head','q')),'restoration')
    return dict(tape=t,solve=w,fee=fee,arms=out)


def unit(g,k,t,r,z):
    v=r['arms']['beam']
    a=z['arms']['beam']['16']
    require(v['sha']==a['artifact']==digest(v['raw'].encode()) and a['ok'],'origin')
    msg,c=measure(strip,v['s'])
    donor=dict(artifact=v['sha'],buy=t['cost'],fit=v['cost'],head=a['fee'],
               stripping=c,bytes=len(msg))
    good,bad=[transfer(g,k,msg,b) for b in (False,True)]
    require(good['arms']['intact']['work']['packet']==bad['arms']['intact']['work']['packet'],
            'constant message')
    return dict(g=g,k=k,donor=donor,good=good,bad=bad)


if __name__=='__main__':
    t,r,z=[read(m+'-rival') for m in ('buy','beam','grade-beam')]
    archive('reuse',lambda g,k:unit(g,k,t[g,k],r[g,k],z[g,k]))
