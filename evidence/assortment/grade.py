"""Fit only the output rotation. Evaluate the exact frozen bytes at both times."""
import sys
import numpy as np
from lab.integer_batch import Program,run
from . import port,host
from .compile import emit,POWERS
from .records import read,archive,digest,canonical,measure,total,require,eligible


def endpoints(raw,x):
    m=Program.load(raw)
    require(raw==m.dump(),'round trip')
    v=run(m,x)[:,-1]
    b=(v[:,None]//POWERS)%7
    require((v==b@POWERS).all() and (b.sum(1)==6).all(),'digits')
    return b


def refit(raw,x,y):
    port.check(x,y)
    b=endpoints(raw,np.array(x))
    errors=[int(np.abs(np.roll(b,j,axis=1)-y).sum()) for j in range(8)]
    return errors.index(min(errors)),errors


def one(t,v,n,goal):
    x,y=t['x'][:n],t['y'][:n]
    require(digest(v['raw'].encode())==v['sha'],'program')
    (h,errors),c=measure(refit,v['raw'],x,y)
    f,consumer=measure(endpoints,v['raw'],goal[0])
    a=np.roll(f,h,axis=1)
    ok=t['ok'] and eligible(total(v['cost'],c))
    hits=np.minimum(a,goal[1]).reshape(2,128,8).sum((1,2))
    return dict(head=h,errors=errors,fee=c,execution=consumer,ok=ok,
                prefix=digest(canonical([x,y])),artifact=v['sha'],
                prediction=a.astype('u1').tobytes().hex(),feature=digest(f.astype('u1').tobytes()),
                strata=hits.tolist(),q=int(hits.sum())/1536 if ok else 0.)


def evaluate(t,r,reference):
    g,k=t['g'],t['k']
    require((r['g'],r['k'],r['sha'])==(g,k,t['sha']),'transcript')
    extra={}
    if reference:
        v,c=measure(emit,host.reference(host.device(g,k)))
        extra['oracle']=dict(v,cost=c)
    goal=host.goals(g,k)
    arms={m:{n:one(t,v,n,goal)for n in ((32,) if m.endswith('-cold') else (16,32))}
          for m,v in (r['arms']|extra).items()}
    for m in arms:
        if m.startswith('identity'):
            for n,a in arms[m].items():
                b=arms[m.replace('identity',r['audit'])][n]
                require(all(a[k]==b[k] for k in ('head','errors','prediction','feature','artifact')),
                        'replay')
    return dict(g=g,k=k,sha=t['sha'],arms=arms,extras=extra,
                pages=digest(goal[0].astype('u1').tobytes()),
                truth=digest(goal[1].astype('u1').tobytes()))


def unit(t,r,reference):
    v,c=measure(evaluate,t,r,reference)
    return dict(v,cost=c)


if __name__=='__main__':
    stage=sys.argv[1]
    for name in sys.argv[2:]:
        t=read('buy-'+name)
        f=read(stage+'-'+name)
        archive('grade-'+stage+'-'+name,lambda g,k:unit(t[g,k],f[g,k],stage=='base'))
