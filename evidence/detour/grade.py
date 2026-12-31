"""Fresh offset from the actual frozen computation, followed by a new four-page run."""
import sys
import numpy as np
from lab.integer_batch import Program,run
from itinerary import port
from . import host
from .compile import emit
from .records import read,archive,digest,canonical,measure,total,require,eligible


def endpoints(raw,stream):
    p=Program.load(raw)
    require(raw==p.dump(),'round trip')
    z=run(p,stream)[:,-1]
    require(z.min()>=0 and z.max()<4,'destination')
    return z


def refit(raw,x,y):
    port.check(x,y)
    f=endpoints(raw,port.paid(x))
    counts=np.bincount((np.asarray(y).ravel()-f)%4,minlength=4)
    return int(counts.argmax()),counts.tolist()


def one(t,v,n,goal):
    x,y=t['x'][:n],t['y'][:n]
    require(digest(v['raw'].encode())==v['sha'],'program')
    (h,votes),c=measure(refit,v['raw'],x,y)
    f,consumer=measure(endpoints,v['raw'],goal[0])
    a=(f+h)%4
    ok=t['ok'] and eligible(total(v['cost'],c))
    hits=(a==goal[1]).reshape(2,128).sum(1)
    return dict(head=h,counts=votes,fee=c,execution=consumer,ok=ok,
                prefix=digest(canonical([x,y])),artifact=v['sha'],
                prediction=a.astype('u1').tobytes().hex(),feature=digest(f.astype('u1').tobytes()),
                strata=hits.tolist(),q=int(hits.sum())/256 if ok else 0.)


def evaluate(t,r,reference):
    g,k=t['g'],t['k']
    require((r['g'],r['k'],r['sha'])==(g,k,t['sha']),'transcript')
    extra={}
    if reference:
        v,c=measure(emit,host.reference(host.device(g,k)))
        extra['oracle']=dict(v,cost=c)
    x,z=host.goals(g,k)
    goal=port.stream(x),z
    arms={m:{n:one(t,v,n,goal)for n in ((32,) if m.endswith('-cold') else (16,32))}
          for m,v in (r['arms']|extra).items()}
    for m in ('rival','rival-cold'):
        if m in arms:
            for n,a in arms[m].items():
                b=arms[m.replace('rival','identity')][n]
                require(all(a[k]==b[k] for k in ('head','counts','prediction','feature','artifact')),
                        'audit')
    return dict(g=g,k=k,sha=t['sha'],arms=arms,extras=extra,
                pages=digest(x.astype('u1').tobytes()),truth=digest(z.astype('u1').tobytes()))


def unit(t,r,reference):
    v,c=measure(evaluate,t,r,reference)
    return dict(v,cost=c)


if __name__=='__main__':
    stage=sys.argv[1]
    for name in sys.argv[2:]:
        t=read('buy-'+name)
        f=read(stage+'-'+name)
        archive('grade-'+stage+'-'+name,lambda g,k:unit(t[g,k],f[g,k],stage=='base'))
