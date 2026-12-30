import sys,json,resource,time
import numpy as np
from .graph import check
from .worlds.layers import job,setup
from .layer_rule import Conflicts,fit,build,shortest,compile_rule,cold,best,N
from .growing import Belief,calibrate,plan,X,expand,pooled_fit
from .layer_trial import run,estimator


def practice(seed):
    cases=[]
    for j in range(16):
        rng=np.random.default_rng([seed,723,j])
        # Disjoint histories. Only individual layers, never both together.
        f=job(-seed,j,('keep','config','invert','command')[j%4])
        # Random renaming prevents a role preference from these histories.
        perm=rng.permutation(N)
        raw=rng.choice(4096,32,replace=False).tolist()
        cases.append([(x,f(int(X[x,perm]@(1<<np.arange(N))))) for x in raw])
    prior,loss=calibrate(cases)
    return cases,prior,loss,plan(prior,np.random.default_rng([seed,70]))


def arms(t,rows,extra=None):
    y=fit(t,rows) if extra is None else pooled_fit(t,extra,rows)
    p=compile_rule(t,y)
    return dict(tree=t,weights=y,nodes=len(p.ops),bytes=len(p.dump()))


def acquire(h,j,kind,prior,script,how):
    f=job(h,j,kind)
    rng=np.random.default_rng([h,j,147])
    raw=setup(h,j)[1]
    rows=[(x,f(x)) for x in raw]
    b=Belief()
    for x,y in rows:
        b.hear(x,y)
    frozen8=b.graph(prior)[0]
    log=[]
    t0=time.process_time()
    for i in range(8):
        choices=rng.choice(4096,96,replace=False)
        if how=='blind':
            choices[0]=script[i]
        z,_,p=b.compute(prior,choices)
        scores=p*(1-p)
        index=0 if how in ('cut','blind') else int(scores.argmax())
        x=int(choices[index])
        check(0<=p[index]<=1.000000001)
        log.append(dict(test=x,p=float(p[index]),score=float(scores[index]),evidence=z,
                        structure=b.graph(prior)[0],unrefuted=[int(m.sum()) for m in b.ok]))
        answer=f(x)
        b.hear(x,answer)
        rows.append((x,answer))
    fixed,paths,z=b.graph(prior)
    elapsed=time.process_time()-t0
    if how=='live':
        design=np.random.default_rng([h,j,901]).choice(len(X),512,replace=False)
        extended,extra=expand(b,prior,fixed,design)
    tail=np.random.default_rng([h,j,345]).choice(4096,16,replace=False).tolist()
    rows.extend((x,f(x)) for x in tail)
    result=dict(h=h,j=j,kind=kind,how=how,paths=paths,trace=log,rows=rows,
                cpu=elapsed,checks=b.checks,read={})
    for n in (16,32):
        data=rows[:n]
        start=time.process_time()
        reset=Belief.batch(data)
        rebuilt=reset.graph(prior)[0]
        elapsed=time.process_time()-start
        if n==16:
            check(fixed==rebuilt and all(np.array_equal(x,y) for x,y in zip(reset.ok,b.ok)))
        # Remove the root by wiring its selector to false.
        trees=dict(live=fixed,restore=fixed,cut=fixed[1],restart=rebuilt)
        if how=='live':
            sparse=best(cold(data),data)
            small,visits=shortest(data)
            trees.update(neutral=reset.graph((.35,.5))[0],freeze8=frozen8,
                         subset=build(sparse,data),shortest=small if small is not None else rebuilt)
        records={k:arms(v,data) for k,v in trees.items()}
        if how=='live':
            records['expanded']=dict(**arms(extended,data,extra),extra=extra)
            records['expanded_flat']=arms(extended,data)
            # Independent batch reconstruction, same simulated contexts.
            tg,te=expand(reset,prior,rebuilt,design)
            records['expanded_cold']=dict(**arms(tg,data,te),extra=te)
            if n==16:
                check(records['expanded_cold']==records['expanded'])
        result['read'][n]=dict(cold=elapsed,arms=records)
    return result


def history(h):
    t=time.process_time()
    cases,prior,note,script=practice(h)
    model,ignored,_=estimator(h)
    yield dict(h=h,cases=cases,prior=prior,scores=note,blind=script,training=time.process_time()-t)
    for j in range(4):
        for kind in ('keep','invert','config','command','both'):
            # Both fresh software agents share setup and tail, first-panel solver
            # also sees the conditional learner's actual data in subset control.
            old=run(h,j,kind,model,ignored,'live')
            yield dict(old=old,**{m:acquire(h,j,kind,prior,script,m) for m in ('live','blind','cut')},
                       untaught=acquire(h,j,kind,(.35,.5),script,'live'))
    yield dict(cpu=time.process_time()-t,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    with open(sys.argv[2],'x') as f:
        for row in history(int(sys.argv[1])):
            print(json.dumps(row,separators=(',',':')),file=f,flush=True)
