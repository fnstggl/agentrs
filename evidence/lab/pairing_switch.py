"""Second and final intervention on allocation. Score after all purchases and graph selections."""
import json,time,sys,copy
from pathlib import Path
import numpy as np
from .pairing import Belief, Space, blind_plan
from .pairing_run import restart
from .worlds.pairing import problem

def weights(log):
    mass=np.exp(log-log.max())
    return mass/mass.sum()

def design(root,panel,x0,y0,sale,test,buy,mode):
    # No history weighting, full history weighting or learning which applies.
    model=root.fork()
    x,y=list(x0),list(y0)
    trace=[]
    if mode=='blind':
        plan=blind_plan(model,sale[8:],test,8)
    old,flat,mix=[p.prior for p in panel.values()]
    for tick in range(8):
        ll=model.log-mix
        wo,wf=weights(ll+old),weights(ll+flat)
        w=dict(old=wo,flat=wf,balanced=.5*(wo+wf),mix=weights(model.log),blind=weights(model.log))[mode]
        opts=sale[~np.isin(sale,x)]
        if mode=='blind':
            j=plan[tick]
        else:
            z=model.space.score(w,model.prob,opts,test)
            j=int(opts[z.argmax()])
        p=model.prob[np.arange(len(w)),model.space.cells[:,j]]
        trace.append([j,float(wo@p),float(wf@p),float(weights(model.log)@p),float(weights(model.log)@(np.exp(old-mix)/2))])
        x.append(j)
        y.append(buy(j))
        model.observe(j,y[-1])
    result=dict(x=x,y=y,trace=trace,root=root.digest(),selections={},graphs={})
    for n in [16,32]:
        if n==32:
            for j in sale:
                if len(x)==32:
                    break
                if int(j) not in x:
                    x.append(int(j))
                    y.append(buy(int(j)))
                    model.observe(x[-1],y[-1])
        for name,space in panel.items():
            w,p=model.current()
            if name!='mix':
                w=weights(model.log-mix+space.prior)
            k=space.select(w,p,test)[0]
            result['selections'][name+str(n)]=k
            if n==16:
                result['graphs'][name]=space.graph(k).dump()
            if name=='mix':
                cold,_,wc,pc=restart(space,x,y,test)
                assert cold==k and np.allclose(w,wc,atol=1e-12,rtol=0) and np.allclose(p,pc,atol=1e-12,rtol=0)
        if n==16:
            result['graphs']['cut']=model.space.graph(result['selections']['mix16'],True).dump()
    return result

def spaces(a,b):
    old,flat=Space(a,b),Space(a,b,'flat')
    assert np.array_equal(old.cells,flat.cells)
    combined=copy.copy(old)
    combined.prior=np.logaddexp(old.prior,flat.prior)-np.log(2.)
    return dict(old=old,flat=flat,mix=combined)

def run(seed,i):
    start=time.process_time_ns()
    (a,b,sale,test,other),target,_=problem(seed,i)
    space=spaces(a,b)
    def buy(x):
        assert x in sale
        return int(target[x])
    root=Belief(space['mix'])
    x0=sale[:8].tolist()
    y0=[buy(x) for x in x0]
    for x,y in zip(x0,y0):
        root.observe(x,y)
    base=root.digest()
    out=dict(seed=seed,i=i,setup=time.process_time_ns()-start,arms={})
    for mode in ('old','flat','mix','balanced','blind'):
        start=time.process_time_ns()
        record=design(root,space,x0,y0,sale,test,buy,mode)
        assert record['root']==base and root.digest()==base
        record['ns']=time.process_time_ns()-start
        out['arms'][mode]=record
    return out

if __name__=='__main__':
    seed=int(sys.argv[1])
    with (Path(sys.argv[2])/('h%d.jsonl'%seed)).open('x') as f:
        for i in range(16):
            print(json.dumps(run(seed,i),separators=(',',':')),file=f,flush=True)
