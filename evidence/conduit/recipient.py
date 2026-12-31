"""Calibrated socket interface, partial anonymous predicates and release."""
import sys
import numpy as np
from . import bank,host,port,buy,guide,grade
from .records import read,archive,require,canonical,digest,measure,total,eligible
from .revise import priors
from .compile import emit

START=692300


def sockets(g):
    return np.random.default_rng(g+875000).permutation(30).tolist()[:15],\
           np.random.default_rng(g+876000).permutation(30).tolist()


def equipment(g,k,kind):
    new=host.device(g,k)
    if new[0][0]==0:
        return new
    (m,p),h=host.device(g-100,k)
    if kind=='stranger':
        return new[0],1-h
    require(kind=='shared','kind')
    a,b=sockets(g)
    mapping=dict(zip(a,b[:15]))
    extra=iter(b[15:])
    return [m,[mapping[j] if j in mapping else next(extra) for j in p]],1-h


def fragment(spec,slots):
    m,p=spec
    if not m:
        return []
    names={t:j for j,t in enumerate(slots)}
    def token(i):
        return [int(m==2 and i<12),names[p[i]]]
    out=[]
    for layer in range(4):
        for j in (0,2,4):
            for left in (j,(j+5)%6):
                for right in (j,j+1):
                    u,v=6*layer+left,6*layer+6+right
                    if p[u] in names and p[v] in names:
                        out.append(token(u)+token(v))
    return sorted(out)


def wrong(msg):
    return sorted([u,(a+1)%15,v,(b+1)%15] for u,a,v,b in msg)


def packet(msg):
    # Four fixed bytes per predicate. Wire size is independent of slot names.
    return bytes(value for row in msg for value in row)


def unpack(b):
    require(len(b)%4==0,'message length')
    return [list(b[j:j+4]) for j in range(0,len(b),4)]


def receive(x,y,slots,wire,param,group):
    msg=unpack(wire)
    q={tuple(term) for term in msg}
    def adjust(values,rows,m):
        hits=[sum(tuple(p) in q for p in fragment([m,row],slots)) for row in rows]
        return values+8*np.asarray(hits)
    spec,work=bank.pick(x,y,group,param,'guided',adjust)
    return dict(emit(spec),work=work,prefix=digest(canonical([x,y])),
                matched=sum(tuple(p) in q for p in fragment(spec,slots)))


def order(spec,h,g):
    rng=np.random.default_rng(g+834000)
    x=port.OPEN+rng.integers(1<<30,size=(10,8)).tolist()
    for w in x:
        port.validate(w)
    return x,host.response(spec,h,x).tolist()


def unit(g,k,kind,sender,prior):
    src,slots=sockets(g)
    slots=slots[:15]
    msg,c=measure(fragment,sender['spec'],src)
    x_y,price=measure(order,*equipment(g,k,kind),g)
    x,y=x_y
    t=digest(canonical([x,y]))
    group,b=measure(bank.generate,x,y,'block')
    par,fee=prior
    arms={}
    for arm,terms in [('local',[]),('intact',msg),('delete',[]),('wrong',wrong(msg)),('restore',msg)]:
        out,f=measure(receive,x,y,slots,packet(terms),par,group)
        arms[arm]=dict(out,cost=total(b,f,fee),build=f,message=digest(packet(terms)),wire_bytes=len(packet(terms)))
    require(arms['local']['raw']==arms['delete']['raw'] and
            arms['intact']['raw']==arms['restore']['raw'],'restoration')
    return dict(g=g,k=k,kind=kind,x=x,y=y,sha=t,cost=price,ok=eligible(price),moves=312,
                sender=sender['sha'],donor_fit=sender['cost'],encode=c,bytes=len(canonical(msg)),wire_bytes=len(packet(msg)),
                message=msg,wrong=wrong(msg),slots=slots,group=group,search=b,load=fee,arms=arms)


def evaluate(t):
    g,k,kind=t['g'],t['k'],t['kind']
    goal=host.goals(g)
    actual=host.response(*equipment(g,k,kind),goal)
    return dict(g=g,k=k,sha=t['sha'],arms={m:{12:grade.grade_one(t,v,12,goal,actual)}
                                           for m,v in t['arms'].items()})


if __name__=='__main__':
    if sys.argv[1]=='fit':
        donors=read('conditional-uniform')
        params={g:priors(g-100)['guided'] for g in range(START,START+8)}
        for kind in ['shared','stranger']:
            def task(g,k):
                return unit(g,k,kind,donors[g-100,k]['arms']['block-guided'],params[g])
            archive('receive-'+kind,task,start=START)
    elif sys.argv[1]=='grade':
        for kind in ['shared','stranger']:
            t=read('receive-'+kind,START)
            archive('grade-receive-'+kind,lambda g,k:evaluate(t[g,k]),start=START)
    else:
        raise ValueError('action')
