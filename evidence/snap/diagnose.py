"""Supplemental release and receipt operations."""
from . import port,grade,project,search
from .compile import emit
from .records import canonical,digest,total,eligible,require


def tape(x,y,events,paid):
    port.check(x,y)
    require(0<paid<=len(x) and len(events)==len(x),'purchases')
    return dict(x=x,y=y,events=events,sha=digest(canonical([x,y])),
                moves=14*paid,resets=paid,positions=4*paid,coordinates=8*paid,commits=4*paid,
                reads=paid,replies=4*paid,recycled=len(x)-paid)


def bill(t,v,c,w,goals,n=None,previous=()):
    n=len(t['x']) if n is None else n
    r=grade.one(t,dict(v,cost=c),n,goals)
    charge=total(*previous,c,r['fee'])
    if not eligible(charge,20):
        r.update(ok=False,q=0.)
    return dict(body=v,work=w,charge=c,cumulative=charge,score=r)


def issue(h,x,y,mode='protected'):
    inputs=project.prepare(x,y)
    s,w=project.synthesize(h,x,y,inputs,mode)
    return emit(s),w,inputs[0]


def loss(s,x,y):
    a=search.simulate([search.pack(s)],x)[0]
    n=int((a!=y).sum())
    return min(n,a.size-n)
