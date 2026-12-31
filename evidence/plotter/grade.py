"""Evaluator process. Reset both state and head at each release."""
import sys
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
from .records import total,read,archive,measure,eligible,digest,canonical,require,FIRST
from . import host
from .compile import emit


def predict(raw,x):
    vm=Program.load(raw)
    require(vm.dump()==raw,'noncanonical graph')
    return run(vm,x).astype(np.uint8)


def calibrate(raw,x,y):
    if not len(x):
        return 0
    words=np.zeros((len(x),32),np.int64)
    for i,row in enumerate(x):
        words[i,:len(row)]=row
    pred=predict(raw,words)
    errors=sum(int(np.count_nonzero(p[:len(row)]!=row)) for p,row in zip(pred,y,strict=True))
    return int(2*errors>sum(map(len,x)))


def floor(f,y):
    counts=np.bincount((f*2+y).ravel(),minlength=4).reshape(2,2)
    return int(counts.min(axis=1).sum())


def grade_one(t,z,n,goal,actual):
    raw=z['raw']
    require(digest(raw.encode())==z['sha'],'artifact')
    x,y=t['x'][:n],t['y'][:n]
    h,fee=measure(calibrate,raw,x,y)
    f,execution=measure(predict,raw,goal)
    pred=f^h
    ok=eligible(total(z['cost'],fee)) and t['ok']
    hit=pred==actual
    return dict(artifact=z['sha'],prefix=digest(canonical([x,y])),head=h,
                fee=fee,execution=execution,ok=ok,hits=int(hit.sum()),floor=floor(f,actual),
                exact=int(hit.all(1).sum()),tail=int(hit[:,-14:].sum()),
                q=float(hit.mean()) if ok else 0.,mask=np.packbits(hit).tobytes().hex(),
                feature=digest(f.tobytes()),prediction=digest(pred.tobytes()))


def unit(t,z,reference=False):
    g,k=t['g'],t['k']
    require((z['g'],z['k'],z['sha'])==(g,k,t['sha']),'join')
    dev,h=host.device(g,k)
    goal=host.goals(g)
    actual=host.flags(dev,h,goal)
    options=z['arms'].copy()
    more={}
    if reference:
        oracle,fee=measure(emit,dev)
        more['oracle']=dict(oracle,cost=fee)
        options.update(more)
    results={m:{n:grade_one(t,v,n,goal,actual)
                  for n in ((32,) if m.endswith('-cold') else (16,32))}
             for m,v in options.items()}
    return dict(g=g,k=k,sha=t['sha'],arms=results,extras=more,
                goal=digest(goal.astype('<i4').tobytes()),gold=digest(actual.tobytes()))


def run_stage(name,first=FIRST):
    t=read('buy-'+name,first)
    z=read('fit-'+name,first)
    def do(g,k):
        a,c=measure(unit,t[g,k],z[g,k],True)
        return dict(a,cost=c)
    archive('grade-'+name,do,start=first)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run_stage(name)
