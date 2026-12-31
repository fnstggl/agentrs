"""Rebuild the two OLS coefficients from zero on an immutable deployment."""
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
    require(((z>=0)&(z<=40)).all() and not np.any(z[:,::2]),'meter')
    return z[:,1::2]


def ols(z,y):
    a=z-z.mean()
    b=y-y.mean()
    d=np.sum(a*a)
    gain=float(np.sum(a*b)/d) if d else 0.
    return [gain,float(y.mean()-gain*z.mean())]


def refit(raw,x,y):
    port.check(x,y)
    return ols(counts(raw,x),np.asarray(y))


def quality(err):
    return np.maximum(0.,1.-np.abs(err)/8)


def one(t,v,n,goals):
    x,y=t['x'][:n],t['y'][:n]
    require(digest(v['raw'].encode())==v['sha'],'immutable deployment')
    (a,b),fee=measure(refit,v['raw'],x,y)
    z,c=measure(lambda:[counts(v['raw'],q) for q,_ in goals])
    errors=[values*a+b-item[1] for values,item in zip(z,goals,strict=True)]
    strata=[float(quality(d).sum()) for d in errors]
    hits=sum(int((np.abs(d)<=1.).sum()) for d in errors)
    features=np.concatenate([r.ravel() for r in z]).astype('<i2').tobytes().hex()
    ok=t['ok'] and eligible(total(v['cost'],fee))
    return dict(artifact=v['sha'],prefix=digest(canonical([x,y])),
                fee=fee,execution=c,head=[a,b],hits=hits,ok=ok,
                features=features,strata=strata,q=sum(strata)/1792 if ok else 0.)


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
            require(out[m][16]['features']==out[m][32]['features'],'stable program')
    for m,scores in out.items():
        if m.startswith('identity'):
            for n,q in scores.items():
                a=out[m.replace('identity',z['audit'])][n]
                require(all(a[j]==q[j] for j in ('artifact','head','hits','features','q')),'replay')
    return dict(g=g,k=k,sha=t['sha'],goals=digest(canonical(goals)),extras=extra,arms=out)


def unit(t,z,reference):
    v,c=measure(evaluate,t,z,reference)
    return dict(v,cost=c)


if __name__=='__main__':
    stage=sys.argv[1]
    for b in sys.argv[2:]:
        t,z=read('buy-'+b),read(stage+'-'+b)
        archive('grade-'+stage+'-'+b,lambda g,k:unit(t[g,k],z[g,k],stage=='base'))
