"""Isolated D01 scoring. Both signs start from zero at every deadline."""
import sys
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
from .records import digest,require,read,archive,total,eligible,canonical,measure,FIRST
from .compile import emit
from . import host


def predict(raw,x):
    vm=Program.load(raw)
    require(vm.dump()==raw,'canonical program')
    f=run(vm,x)
    require(f.min()>=0 and f.max()<=3,'risk')
    return f.astype(np.int8)


def calibrate(raw,x,y):
    if not x:
        return 0
    f=predict(raw,x)
    target=3*np.array(y)
    return int(np.abs(3-f-target).sum()<np.abs(f-target).sum())


def floor(f,actual):
    return sum(min(int(np.abs(actual[f==v]-j).sum()) for j in range(4)) for v in range(4))


def grade_one(t,z,n,goal,actual):
    raw=z['raw']
    require(digest(raw.encode())==z['sha'],'artifact')
    x,y=t['x'][:n],t['y'][:n]
    h,fee=measure(calibrate,raw,x,y)
    f,execution=measure(predict,raw,goal)
    pred=3-f if h else f
    ok=eligible(total(z['cost'],fee)) and t['ok']
    err=np.abs(pred-actual)
    loss=int(err.sum())
    mask=np.sum(err.reshape(-1,4).astype(np.uint8)<<np.array([6,4,2,0],np.uint8),axis=1,dtype=np.uint8)
    return dict(artifact=z['sha'],prefix=digest(canonical([x,y])),head=h,fee=fee,
                execution=execution,ok=ok,loss=loss,floor=floor(f,actual),
                exact=int(np.all(err==0,axis=1).sum()),tail=int(err[:,-8:].sum()),
                q=1-loss/(3*err.size) if ok else 0.,mask=mask.tobytes().hex(),
                feature=digest(f.tobytes()),prediction=digest(pred.tobytes()))


def unit(t,z,reference=False):
    g,k=t['g'],t['k']
    require((z['g'],z['k'],z['sha'])==(g,k,t['sha']),'join')
    dev,h=host.device(g,k)
    goal=host.goals(g)
    actual=host.expected(dev,h,goal)
    extras={}
    if reference:
        oracle,fee=measure(emit,dev)
        extras['oracle']=dict(oracle,cost=fee)
    results={m:{n:grade_one(t,v,n,goal,actual)
                  for n in ((32,) if m.endswith('-cold') else (16,32))}
             for m,v in (z['arms']|extras).items()}
    return dict(g=g,k=k,sha=t['sha'],arms=results,extras=extras,
                goal=digest(goal.astype('<i4').tobytes()),gold=digest(actual.tobytes()))


def run_stage(stage,name,first=FIRST):
    t=read('buy-'+name,first)
    z=read(stage+'-'+name,first)
    def do(g,k):
        a,c=measure(unit,t[g,k],z[g,k],stage=='fit')
        return dict(a,cost=c)
    archive('grade-'+stage+'-'+name,do,start=first)


if __name__=='__main__':
    for name in sys.argv[2:]:
        run_stage(sys.argv[1],name)
