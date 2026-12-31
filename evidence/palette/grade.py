"""Evaluator process. Reset both state and head at each release."""
import sys
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
from .records import total,read,archive,measure,eligible,digest,canonical,require,FIRST
from . import host,port
from .compile import emit


def predict(raw,x):
    vm=Program.load(raw)
    require(vm.dump()==raw,'noncanonical graph')
    return run(vm,port.encode(x))[:,1::2].astype(np.uint8)


def calibrate(raw,x,y):
    if not len(x):
        return 0
    return int(np.mean(predict(raw,x)!=y)>.5)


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
                exact=int(hit.all(1).sum()),tail=int(hit[:,-8:].sum()),
                nested=int(hit[port.depth(goal)>0].sum()),restored=int(hit[goal[:,:,0]==48].sum()),
                q=float(hit.mean()) if ok else 0.,mask=np.packbits(hit).tobytes().hex(),
                feature=digest(f.tobytes()),prediction=digest(pred.tobytes()))


def unit(t,z,reference=False):
    g,k=t['g'],t['k']
    require((z['g'],z['k'],z['sha'])==(g,k,t['sha']),'join')
    dev,h=host.device(g,k)
    goal=host.goals(g)
    actual=host.response(dev,h,goal)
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


def run_stage(method,name,first=FIRST):
    t=read('buy-'+name,first)
    z=read(method+'-'+name,first)
    def do(g,k):
        a,c=measure(unit,t[g,k],z[g,k],method=='fit')
        return dict(a,cost=c)
    archive('grade-'+method+'-'+name,do,start=first)


if __name__=='__main__':
    for name in sys.argv[2:]:
        run_stage(sys.argv[1],name)
