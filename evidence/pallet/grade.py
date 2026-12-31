"""Only a single display offset may change when refitting the identical graph."""
import sys
import numpy as np
from lab.integer_batch import Program,run
from . import port,host
from .compile import emit
from .records import measure,total,require,read,archive,digest,canonical,eligible


def counts(raw,words):
    vm=Program.load(raw)
    require(vm.dump()==raw,'canonical program')
    z=run(vm,port.encode(words))
    require(((z>=3)&(z<=96)).all(),'height')
    return z


def refit(raw,x,y):
    port.check(x,y)
    pre=counts(raw,x)
    hits=[int((pre+i==y).sum()) for i in range(-2,3)]
    return hits.index(max(hits))-2,hits


def one(t,v,n,goals):
    x,y=t['x'][:n],t['y'][:n]
    require(digest(v['raw'].encode())==v['sha'],'immutable deployment')
    (offset,hits),fee=measure(refit,v['raw'],x,y)
    z,c=measure(lambda:[counts(v['raw'],q)for q,_ in goals])
    match=[values+offset==item[1] for values,item in zip(z,goals,strict=True)]
    exact=[int(b.all(1).sum()) for b in match]
    strata=[int(b.sum()) for b in match]
    a=np.concatenate([b.ravel() for b in z])
    ok=t['ok'] and eligible(total(v['cost'],fee))
    return dict(artifact=v['sha'],prefix=digest(canonical([x,y])),
                fee=fee,execution=c,head=offset,hits=hits,ok=ok,
                prediction=(a+offset).astype('<i2').tobytes().hex(),
                feature=digest(a.astype('<i2').tobytes()),strata=strata,
                exact=exact,q=sum(strata)/1792 if ok else 0.)


def evaluate(t,z,reference):
    g,k=t['g'],t['k']
    require((z['g'],z['k'],z['sha'])==(g,k,t['sha']),'pair')
    goals=host.goals(g,k)
    extra={}
    if reference:
        v,c=measure(emit,host.reference(host.device(g,k)))
        extra['oracle']=dict(v,cost=c)
    out={}
    for m,v in (z['arms']|extra).items():
        start=32 if m.endswith('-cold') else 16
        if m!='oracle':
            require(v['prefix']==digest(canonical([t['x'][:start],t['y'][:start]])),'fit input')
        out[m]={n:one(t,v,n,goals) for n in ((32,) if start==32 else (16,32))}
        if start==16:
            require(out[m][16]['feature']==out[m][32]['feature'],'stable program')
    for m,scores in out.items():
        if m.startswith('identity'):
            for n,q in scores.items():
                a=out[m.replace('identity',z['audit'])][n]
                require(all(a[j]==q[j] for j in ('artifact','head','hits','prediction')),'replay')
    return dict(g=g,k=k,sha=t['sha'],goals=digest(canonical(goals)),extras=extra,arms=out)


def unit(t,z,reference):
    v,c=measure(evaluate,t,z,reference)
    return dict(v,cost=c)


if __name__=='__main__':
    stage=sys.argv[1]
    for b in sys.argv[2:]:
        t,z=read('buy-'+b),read(stage+'-'+b)
        archive('grade-'+stage+'-'+b,lambda g,k:unit(t[g,k],z[g,k],stage=='base'))
