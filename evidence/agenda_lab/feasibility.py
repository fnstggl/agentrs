"""Practical headroom and proposal diagnosis on known practice programs."""
from practice import tree
from search import *
from time import process_time
import json

def practice(seed,depth):
    r=np.random.default_rng([seed,depth])
    x=r.integers(0,256,(160,8),dtype=np.int16)
    x[0]=0
    p=tree(r,depth)
    return p,x,run(p,x)

def inspect(p,x,y):
    subs=sorted(parts(p),key=str)
    labels=[run(a,x) for a in subs]
    class Seen:
        def __init__(self):self.hit=set()
        def observe(self,k,terms,V):
            for j,z in enumerate(labels):
                if j in self.hit:continue
                for i in np.flatnonzero((V==z[:len(V[0])]).all(1)):
                    if np.array_equal(run(terms[i],x),z):
                        self.hit.add(j)
                        break
        def kept(self,s):
            return [j for j,z in enumerate(labels) if any(np.array_equal(z,run(g,x)) for gs in s.layers.values() for g in gs)]
    return Seen(),subs

def check(seed,d,model):
    p,x,y=practice(seed,d)
    out=dict(seed=seed,d=d,target=p,arms={})
    for name,rule,steps in [('learn','learn',[16]),('error','error',[16]),('random','random',[16]),
         ('fit','fit',[16]),('continue','learn',[8,12,16]),('restart','learn',[16]),
         ('full','learn',[32]),('short','fit',[16])]:
        wide=16 if name in ('restart','full') else 10
        a=Agenda(model,seed,rule)
        parts_log=[]
        for n in steps:
            z,subs=inspect(p,x,y)
            # score cost without instrumentation in a separate identical replay
            q=a.grow(list(zip(x[:n],y[:n])),wide,depth=3 if name=='short' else 6,observe=z.observe)
            parts_log.append(dict(available=sorted(z.hit),kept=z.kept(a)))
        b=Agenda(model,seed,rule)
        for n in steps:sel=b.grow(list(zip(x[:n],y[:n])),wide,depth=3 if name=='short' else 6)
        assert sel==q and a.work==b.work
        out['arms'][name]=dict(selected=q,fit=int((run(q,x[:n])==y[:n]).sum()),
            grade=int((run(q,x[32:])==y[32:]).sum()),trace=parts_log,work=dict(b.work),cpu=b.cpu)
    out['terms']=subs
    return out
if __name__=='__main__':
    model=Model.load()
    for i in range(7200,7224):
        for d in (3,5,6):print(json.dumps(check(i,d,model),separators=(',',':')),flush=True)
