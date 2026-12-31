"""Isolated evaluator. A fresh readout only sees pairs of deployed energies."""
import sys
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
from .records import total,read,archive,measure,eligible,digest,canonical,require
from . import host,port
from .compile import emit


def predict(raw,x):
    vm=Program.load(raw)
    require(vm.dump()==raw,'noncanonical graph')
    return port.unpack(run(vm,port.pack(x))[:,1::2])


def calibrate(raw,x,y):
    return port.refit(predict(raw,x),y)


def grade_one(t,z,n,goal,actual):
    raw=z['raw']
    require(digest(raw.encode())==z['sha'],'artifact')
    x,y=t['x'][:n],t['y'][:n]
    h,fee=measure(calibrate,raw,x,y)
    f,execution=measure(predict,raw,goal)
    b,*w=h['h']
    pred=b+f@w
    err=np.abs(pred-actual)
    ok=eligible(total(z['cost'],fee)) and t['ok']
    hit=err<=160
    return dict(artifact=z['sha'],prefix=digest(canonical([x,y])),head=h,
                fee=fee,execution=execution,ok=ok,hits=int(hit.sum()),mae=float(err.mean()),
                first=int(hit[:64].sum()),tail=int(hit[:,8:].sum()),
                q=float(hit.mean()) if ok else 0.,mask=np.packbits(hit).tobytes().hex(),
                feature=digest(f.astype('<i4').tobytes()),prediction=digest(pred.astype('<f8').tobytes()))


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
                goal=digest(goal.astype('<i4').tobytes()),gold=digest(actual.astype('<f8').tobytes()))


def run_stage(method,name,first=611300):
    t=read('buy-'+name,first)
    z=read(method+'-'+name,first)
    def do(g,k):
        a,c=measure(unit,t[g,k],z[g,k],method=='fit')
        return dict(a,cost=c)
    archive('grade-'+method+'-'+name,do,start=first)


if __name__=='__main__':
    for name in sys.argv[2:]:
        run_stage(sys.argv[1],name)
