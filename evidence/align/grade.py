"""Independent process for head fitting and later clean judgments."""
import sys
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
from . import host
from .compile import emit
from .records import (archive,read,digest,canonical,require,total,eligible,measure,FIRST)


def predict(raw,x):
    p=Program.load(raw)
    require(p.dump()==raw,'canonical')
    return run(p,x).astype('<i2')


def refit(raw,x,y):
    if not x:
        return 1
    u=predict(raw,x).astype(np.int64)
    return 1 if int((u*y).sum())>=0 else -1


def floor(f,gold):
    # Minimum number wrong for an unrestricted deterministic head of f only.
    u=np.unique(np.column_stack((f.ravel(),gold.ravel())),axis=0,return_counts=True)
    stats={}
    for (a,_),b in zip(*u,strict=True):
        stats[a]=max(int(b),stats.get(a,0))
    return int(f.size-sum(stats.values()))


def score(f,h,gold):
    pred=f*h
    hit=pred==gold
    return dict(floor=floor(f,gold),exact=int(hit.all(1).sum()),hits=int(hit.sum()),
                tail=int(hit[:,-6:].sum()),mask=np.packbits(hit).tobytes().hex(),
                feature=digest(f.astype('<i2').tobytes()),prediction=digest(pred.astype('<i2').tobytes()))


def one(t,v,n,goal,gold):
    x,y=t['x'][:n],t['y'][:n]
    raw=v['raw']
    require(digest(raw.encode())==v['sha'],'bytes')
    h,c=measure(refit,raw,x,y)
    f,e=measure(predict,raw,goal)
    ok=t['ok'] and eligible(total(v['cost'],c))
    z=score(f,h,gold)
    return dict(z,head=h,artifact=v['sha'],prefix=digest(canonical([x,y])),fee=c,execution=e,
                ok=ok,q=z['hits']/gold.size if ok else 0.)


def unit(t,b,reference):
    g,k=t['g'],t['k']
    require((b['g'],b['k'],b['sha'])==(g,k,t['sha']),'link')
    s,h=host.device(g,k)
    goal=host.goals(g)
    gold=host.gold(s,h,goal)
    options=b['arms'].copy()
    extras={}
    if reference:
        v,c=measure(emit,s)
        extras['oracle']=dict(v,cost=c)
        options.update(extras)
    arms={m:{n:one(t,v,n,goal,gold) for n in ((32,) if m.endswith('-cold') else (16,32))}
          for m,v in options.items()}
    return dict(g=g,k=k,sha=t['sha'],arms=arms,extras=extras,goal=digest(goal.astype('<i4').tobytes()),
                gold=digest(gold.astype('<i2').tobytes()))


def run_stage(stage,name,first=FIRST):
    t=read('buy-'+name,first)
    rows=read(stage+'-'+name,first)
    def grade(g,k):
        z,c=measure(unit,t[g,k],rows[g,k],stage=='base')
        return dict(z,cost=c)
    archive('grade-'+stage+'-'+name,grade,start=first)


if __name__=='__main__':
    for name in sys.argv[2:]:
        run_stage(sys.argv[1],name)
