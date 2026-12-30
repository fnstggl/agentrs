"""Pilot. Public port is the commissioned examples, then one bit per paid execution."""
import json,time,resource,sys
import numpy as np
from .graph import check,Program
from .policy import Margins,investigate,STOP
from .schema import Goal,View
from .layer_rule import (shortest,Conflicts,cold,best,bits,fit,route,build,words,
                         compile_rule,candidates,forecast,FULL,N)
from .worlds.layers import job,setup

def encode(signal,v,a):
    u,k=signal[a[1][0]]
    return (('both',int(round(u*4)),int(round(k*4))),('u',int(round(u*4))),('k',int(round(k*4))))


def estimator(seed):
    # Training on arbitrary Boolean responses, without the two software APIs.
    rng=np.random.default_rng([seed,32])
    train=[]
    words_=np.arange(1<<N)
    labels=[]
    work=0
    for episode in range(96):
        size=int(rng.integers(1,5))
        ix=rng.choice(N,size,replace=False)
        table=rng.integers(2,size=1<<size)
        truth=table[sum((words_>>j&1)<<i for i,j in enumerate(ix))]
        labels.append(truth)
        c=Conflicts()
        for i in rng.choice(1<<N,8+episode%8,replace=False).tolist():
            c.add(i,int(truth[i]))
        offers=candidates(c,rng,12)
        targets=rng.choice(1<<N,64,replace=False)
        def evaluate(d):
            t=build(d.choose(),d.rows)
            head=fit(t,d.rows)
            return float(np.mean([head[route(t,int(x))]==truth[x] for x in targets]))
        x,_,_=forecast(c,offers)
        ref=evaluate(c)
        for j,i in enumerate(offers):
            v=Conflicts()
            v.supports=c.supports[:]
            v.rows=c.rows[:]
            v.witness=c.witness.copy()
            v.add(i,int(truth[i]))
            train.append((encode(x,None,(2,(j,))),evaluate(v)-ref))
            work+=v.tried
    # Greedy split on training prediction histories, independent of the recipient.
    samples=rng.choice(1<<N,512,replace=False)
    predictions=np.array(labels)[:,samples]
    hist=np.zeros(96,int)
    script=[]
    for _ in range(8):
        collisions=np.zeros(len(samples))
        for k in np.unique(hist):
            on=hist==k
            n=predictions[on].sum(0)
            collisions+=n*n+(on.sum()-n)**2
        collisions[script]=np.inf
        pick=int(collisions.argmin())
        script.append(pick)
        hist=2*hist+predictions[:,pick]
    return Margins().fit(train),samples[script].tolist(),work


def step(c,model,rng,ask,emit,override=None,cut=False):
    offers=candidates(c,rng)
    val,p,mass=forecast(c,offers)
    view=View(tuple((i,tuple(words(w))) for i,w in enumerate(offers)),Goal(0,0),
              tuple((2,(i,)) for i in range(len(offers)))+(STOP,),(1,)*len(offers)+(0,),1)
    logits=investigate(model,np.zeros_like(val) if cut else val,view,encode)
    a=max(range(len(offers)),key=lambda i:logits[2,(i,)])
    w=offers[a] if override is None else override
    if override is not None:
        val,p,mass=forecast(c,[w])
        a=0
    emit(dict(n=len(c.rows),test=w,votes=[float(mass[p[a]==k].sum()) for k in (0,.5,1)],
              supports=c.supports.copy(),stop=max(logits.values())<=0))
    c.add(w,ask(w))


def run(seed,j,kind,model,script,mode):
    _,prefix=setup(seed,j)
    instance=job(seed,j,kind)
    log=[]
    calls=[]
    def ask(x):
        y=instance(x)
        calls.append((x,y))
        return y
    c=Conflicts()
    for x in prefix:
        c.add(x,ask(x))
    rng=np.random.default_rng([seed,j,123])
    def emit(r):
        check(len(calls)==r['n'])
        log.append(r)
    t=time.process_time()
    for i in range(8):
        step(c,model,rng,ask,emit,override=script[i] if mode=='blind' else None,cut=mode=='cut')
    t1=time.process_time()
    chosen=c.choose()
    t0=build(chosen,c.rows)
    prior=Conflicts()
    for x,y in calls[:8]:
        prior.add(x,y)
    tail=np.random.default_rng([seed,j,345]).choice(1<<N,16,replace=False).tolist()
    for x in tail:
        ask(x)
    rec=dict(h=seed,j=j,kind=kind,mode=mode,trace=log,calls=calls,pick=chosen,
             branches=c.tried,live_s=t1-t,witness=list(c.witness.items()),read={})
    for k in (16,32):
        rows=calls[:k]
        start=time.process_time()
        pool=cold(rows)
        top=best(pool,rows)
        t2=time.process_time()
        # Separate exact replay check, independent of the batch sweep.
        r=Conflicts()
        for x,y in rows:
            r.add(x,y)
        check(pool==r.supports)
        if k==16:
            check(pool==c.supports and top==chosen)
        # Single-coordinate and pair library plus a full unpruned subset map.
        def err(s):
            counts={}
            for x,y in rows:
                counts[x&s]=counts.get(x&s,0)+2*y-1
            return -sum(map(abs,counts.values())),s.bit_count(),s
        lib=min((s for s in range(1<<N) if s.bit_count()<=2),key=err)
        rnd=int(np.random.default_rng([seed,j,678]).choice(c.supports))
        graphs=dict(live=t0,restore=t0,restart=build(top,rows),freeze8=build(prior.choose(),prior.rows),
                    unmerged=build(chosen,c.rows,False),random=build(rnd,c.rows),
                    cut=t0[1] if type(t0)==list else t0,library=build(lib,rows,False))
        tree,visits=shortest(rows)
        graphs["shortest"]=tree if tree is not None else graphs["restart"]
        results={}
        for name,g in graphs.items():
            y=fit(g,rows)
            program=compile_rule(g,y)
            results[name]=dict(tree=g,weights=y,nodes=len(program.ops),bytes=len(program.dump()))
        rec['read'][k]=dict(arms=results,dp_visits=visits,dp_failed=tree is None,cold_s=t2-start,pool=pool)
    return rec


def history(seed):
    t=time.process_time()
    model,script,work=estimator(seed)
    yield dict(h=seed,model=list(model.w.items()),script=script,
               training_s=time.process_time()-t,train_children=work)
    for j in range(4):
        for kind in ('keep','invert','config','command','both'):
            for mode in ('live','blind','cut'):
                yield run(seed,j,kind,model,script,mode)
    yield dict(cpu=time.process_time()-t,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    with open(sys.argv[2],'x') as f:
        for row in history(int(sys.argv[1])):
            print(json.dumps(row,separators=(',',':')),file=f,flush=True)
