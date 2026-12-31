"""Fit a single sign from zero, then replay actual observations on new words."""
import sys
import numpy as np
from lab.integer_batch import run,Program
from . import host
from .port import stream
from .compile import emit
from .records import (read,archive,total,measure,eligible,digest,canonical,require,FIRST)


def predict(raw,x,y):
    model=Program.load(raw)
    require(raw==model.dump(),'round trip')
    f=run(model,stream(x,y))[:,::2]
    require(np.abs(f).max()<=1,'ternary')
    return f.astype(np.int16)


def refit(raw,x,y):
    if not x:
        return 1
    return 1 if int((predict(raw,x,y)*y).sum())>=0 else -1


def score(f,h,z):
    # A best unrestricted ternary head can choose a different direction
    # on each feature value. The deployment head may use only a sign.
    y=h*f
    e=(z-y)**2
    relaxed=sum(min(int(((z[f==j]-a)**2).sum()) for a in (-1,0,1)) for j in (-1,0,1))
    floor=min(int(e.sum()),int(((z+y)**2).sum()))
    return dict(sse=int(e.sum()),tail=int(e[:,-6:].sum()),hits=int((e==0).sum()),
                exact=int((e==0).all(1).sum()),neutral=int((f==0).sum()),
                floor=floor,relaxed=relaxed,feature=digest(f.astype('i1').tobytes()),
                prediction=digest(y.astype('i1').tobytes()),
                error=np.packbits(np.stack((e==1,e==4))).tobytes().hex())


def one(t,v,n,goal):
    x,y=t['x'][:n],t['y'][:n]
    require(digest(v['raw'].encode())==v['sha'],'artifact')
    h,c=measure(refit,v['raw'],x,y)
    a,b,z=goal
    f,exe=measure(predict,v['raw'],a,b)
    r=score(f,h,z)
    ok=t['ok'] and eligible(total(v['cost'],c))
    return dict(r,fee=c,execution=exe,ok=ok,q=1-r['sse']/(4*z.size) if ok else 0.,
                head=h,prefix=digest(canonical([x,y])),artifact=v['sha'])


def unit(t,r,reference):
    g,k=t['g'],t['k']
    require((g,k,t['sha'])==(r['g'],r['k'],r['sha']),'tape')
    extra={}
    if reference:
        d=host.device(g,k)
        v,c=measure(emit,host.reference(d))
        extra['oracle']=dict(v,cost=c)
    goal=host.goals(g,k)
    arms={m:{n:one(t,v,n,goal) for n in ((32,) if m.endswith('-cold') else (16,32))}
          for m,v in (r['arms']|extra).items()}
    return dict(g=g,k=k,sha=t['sha'],arms=arms,extras=extra,
                goals=[digest(v.astype('i1').tobytes()) for v in goal])


def run_stage(stage,buyer,start=FIRST):
    t=read('buy-'+buyer,start)
    opts=read(stage+'-'+buyer,start)
    def do(g,k):
        v,c=measure(unit,t[g,k],opts[g,k],stage=='base')
        return dict(v,cost=c)
    archive('grade-'+stage+'-'+buyer,do,start=start)


if __name__=='__main__':
    for name in sys.argv[2:]:
        run_stage(sys.argv[1],name)
