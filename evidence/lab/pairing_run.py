"""Development acquisitions. Store observations, choices and single-graph exports before grading."""
import json,sys,time,resource
from pathlib import Path
import numpy as np
from .pairing import Belief,Space,blind_plan
from .worlds.pairing import problem

def restart(space,x,y,test):
    # Deliberately batch in reverse order. Compute sufficient counts from raw observations.
    counts=space.start()
    for j,k in reversed(list(zip(x,y))):
        space.update(counts,j,k)
    return space.choose(counts,test)

def encode(space,k):
    i,j=space.pairs[k]
    return [int(k),list(space.left[i][0]),list(space.right[j][0])]

def examine(public,buy,seed,i):
    a,b,sale,test,other=public
    bill={}
    def clock(label):
        nonlocal start
        now=time.process_time_ns()
        bill[label]=now-start
        start=now
    start=time.process_time_ns()
    space=Space(a,b)
    root=Belief(space)
    clock('practice')
    xs=list(map(int,sale[:8]))
    ys=[buy(x) for x in xs]
    for x,y in zip(xs,ys):
        root.observe(x,y)
    snap=root.digest()
    clock('prefix')
    planned=blind_plan(root,sale[8:],test,8)
    clock('schedule')
    out={}
    for arm in ('live','blind','random'):
        s=root.fork()
        assert s.digest()==snap
        x,y=xs.copy(),ys.copy()
        trace=[]
        for t in range(8):
            opts=sale[~np.isin(sale,x)]
            if arm=='live':
                j,pre=s.next(opts,test)
            else:
                j,pre=(planned[t] if arm=='blind' else int(opts[0])),[]
            trace.append([j,pre])
            reply=buy(j)
            x.append(j)
            y.append(reply)
            s.observe(j,reply)
            if t==6:
                before=s.fork()
        k,m,w,p=space.select(*s.current(),test)
        g=space.graph(k)
        clock(arm)
        assert root.digest()==snap
        # Refresh through the independent batch path with exactly the live observations.
        batch,mode,wt,pt=restart(space,x,y,test)
        assert np.allclose(w,wt,atol=1e-12,rtol=0) and np.allclose(p,pt,atol=1e-12,rtol=0)
        assert g.dump()==space.graph(batch).dump()
        clock(arm+'_restart')
        record=dict(x=x,y=y,trace=trace,k=encode(space,k),g=g.dump(),snap=snap)
        if arm=='live':
            record.update(cut=space.graph(k,True).dump(),restore=space.graph(k).dump(),
                          map=encode(space,mode),batch=encode(space,batch),
                          before=encode(space,space.select(*before.current(),test)[0]),
                          paid_state=s.digest())
            replay=root.fork()
            for j,r in zip(xs,ys):
                replay.observe(j,r)
            record['replay']=encode(space,space.select(*replay.current(),test)[0])
            record['freeze8']=encode(space,space.select(*root.current(),test)[0])
            clock('counterfactual')
        for j in sale:
            if int(j) not in x:
                x.append(int(j))
                y.append(buy(int(j)))
                if len(x)==32:
                    break
        clock(arm+'_tail')
        if arm=='live':
            for name in ('reuse','flat','library'):
                panel=Space(a,b,mode=name)
                for n in (16,32):
                    best,_,weights,probs=restart(panel,x[:n],y[:n],test)
                    record[name+str(n)]=encode(panel,best)
                    if name=='reuse' and n==16:
                        record['draw']=encode(panel,np.random.default_rng([seed,i,11]).choice(len(weights),p=weights))
                clock(name+'_both')
        out[arm]=record
    return dict(seed=seed,i=i,arms=out,work_ns=bill,possible=len(space.cells),stored_bytes=len(space.cells.tobytes())+
                sum(t.nbytes for t in (space.prior,root.log,root.prob,root.seen,root.balance)),peak_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def run(seed,folder):
    with (Path(folder)/('h%d.jsonl'%seed)).open('x') as f:
        for i in range(16):
            public,truth,_=problem(seed,i)
            legal=set(public[2])
            def purchase(x):
                assert x in legal
                return int(truth[x])
            print(json.dumps(examine(public,purchase,seed,i),separators=(',',':')),file=f,flush=True)
if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
