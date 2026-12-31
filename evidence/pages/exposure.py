"""Judge-only page witnesses and ceilings for current readout access."""
import numpy as np
from . import port,grade,host
from .records import measure,archive,canonical,digest,require
from .compile import emit


def majority(z,y,n):
    return int(np.bincount((2*z+y).ravel(),minlength=2*n).reshape(n,2).max(1).sum())


def distinguish(a,b):
    i,j=a[2][0][0],a[2][1][0]
    w=[i*8,j*8+1,j*8+1,0,0,0]
    # A true old-feature collision with exactly the same last input.
    x=[[8*p,8*j+7,0,0,0,0]for p in (j,i)]
    body=emit([0,0,[]])
    require(grade.bits(body['raw'],x)[:,1].tolist()==[0,0],'occupancy')
    r=[]
    for u in (a,b):
        z=grade.bits(emit(u)['raw'],x)[:,1].tolist()
        require(z==[0,1],'gap')
        r.append(grade.bits(emit(u)['raw'],[w])[0].tolist())
    require(r[0][:3]==[0,0,0] and r[1][:3]==[0,0,1],'memory')
    return dict(gap=x,separate=w,raw=r)


def trial(g,k):
    a,b=[host.device(g,h)[0]for h in ('Neighbor','Header')]
    pair=distinguish(a,b)
    d=host.device(g,k)
    s,sign=d
    for w in port.OPEN:
        require(host.answer((a,sign),w)==host.answer((b,sign),w),'opening')
    goals=host.goals(g,k)
    words=sum([v for v,_ in goals],[])
    y=np.vstack([u for _,u in goals])[:,1:]
    body,c=measure(emit,s)
    z=grade.bits(body['raw'],words)[:,1:]^sign
    require(np.array_equal(z,y)and not np.any((1-z)==y),'controls')
    old=grade.bits(emit([0,0,[]])['raw'],words)[:,1:]
    used=np.asarray([[v for _,v,_ in host.format_pages([0,0,[]],w)]for w in words])[:,:-1]
    q=np.asarray(words)[:,1:]
    return dict(g=g,k=k,body=body,compile=c,flip=sign,pair=pair,
                goals=digest(canonical(goals)),truth=int(z.size),wrong=0,
                old=majority(old,y,2),now=majority(q,y,224),
                old_plus=majority(q+224*used,y,224*13))


def unit(g,k):
    z,c=measure(trial,g,k)
    return dict(z,cost=c)


if __name__=='__main__':
    archive('exposure',unit)
