"""One live trajectory with explicit competitors and an independently reset recipient."""
import numpy as np
from collections import Counter
from itertools import permutations
from memory import D,X,B,apply,size,Evidence,fit,execute,compile_vm
from induction import predict,induce
from quotient import Space,design,describe,compile_key,ids,rename
from exact import solve

def graph(obs,ms,editor,counts):
    x,y=obs.labels()
    pool=[compile_key(m,x,y,editor,counts) for m in ms[:24]]
    counts['graphs']+=len(pool)
    # Use small consistent circuits. Account for every surviving partial observation.
    w,v=zip(*obs.tape)
    def rank(t):
        mismatch=np.count_nonzero(obs.sign*execute(obs.body,apply(t,np.array(w)))!=v)
        return mismatch,size(t)
    return min(pool,key=rank)

def refit(obs,t,mode='live'):
    w,v=zip(*obs.tape)
    a=apply(t,np.array(w))
    return compile_vm(obs.body,t,fit(obs.body,a,v),mode)

def service(prefix,common,read,seed,editor,heads,mode):
    obs=Evidence(prefix)
    space=Space()
    rng=np.random.default_rng(seed)
    log=[]
    stop=mode=='passive'
    count=Counter()
    for i in range(8):
        x,y=obs.labels()
        ms=space.update(x,y)
        chosen=None
        w=common[i]
        if not stop:
            # A blind reader still learns the final program from the real tape.
            # Only its question design sees imagined feedback.
            u,v,c=x,y,ms
            if mode=='blind':
                u=np.unique([q for _,a,_ in log for q in a]+[0])
                v=np.zeros_like(u)
                c=[0]
            menu,pool=design(c,u,v,rng)
            f,r,ts=describe(menu,pool,u,v,obs.body,obs.sign)
            count['offer_forecasts']+=len(ts)*len(menu)
            if mode=='blind':
                score=predict(heads[1],f[:,:3])
            elif mode=='cover':
                score=f[:,4]+.01*f[:,9]+.0001*f[:,0]
            elif mode=='vote':
                score=f[:,9]+.01*f[:,8]
            else:
                if mode=='sever':
                    f[:,8:10]=0.
                score=predict(heads[0],f)
            a=int(score.argmax())
            fee=.005
            stop=bool(score[a]<=fee and mode in ('live','blind','sever'))
            if not stop:
                w=menu[a].tolist()
            chosen=dict(menu=menu.tolist(),candidates=ts,forecasts=r[:,a].tolist(),
                scores=score.tolist(),choice=a,stop=stop,fee=fee,supports=pool)
        reply=read([w])[0].tolist()
        log.append((chosen,w,reply))
        obs.observe(w,reply)
    ms=space.update(*obs.labels())
    count.update(checks=space.checks,eliminated=len(X)-space.live.bit_count())
    t=graph(obs,ms,editor,count)
    return obs,t,refit(obs,t),dict(events=log,work=dict(count),masks=ms)

def pooled(tape,editor,mode,count):
    obs=Evidence(tape[:8])
    for w,y in tape[8:]:
        obs.observe(w,y)
    x,y=obs.labels()
    if mode=='optimal':
        return solve(x,y,count)
    if mode=='gini':
        return induce(x,y,ledger=count)
    masks=Space()
    ms=masks.update(x,y)
    count['checks']=masks.checks
    if mode=='small':
        return compile_key(ms[0],x,y,ledger=count,exact=True)
    return graph(obs,ms,editor,count)

def dependencies(t):
    return set() if isinstance(t,int) else {t[0]}|dependencies(t[1])|dependencies(t[2])

def transplant(donor,obs,fallback):
    # Rebind every field of the *actual* artifact. Reject when no binding fits.
    src=sorted(dependencies(donor))
    x,y=obs.labels()
    if not 0<len(src)<=5:
        return fallback,0,0,None
    # Vectorization compresses evaluation only. No lookup enters the artifact.
    choices=np.asarray(list(permutations(range(D),len(src))),np.int16)
    addr=np.zeros((len(choices),len(x)),np.int16)
    for j,col in enumerate(src):
        addr|=(B[x,choices[:,j,None]].astype(np.int16)<<col)
    compatible=np.flatnonzero((apply(donor,X)[addr]==y).all(1))
    if not len(compatible):
        return fallback,len(choices),0,None
    w,v=zip(*obs.tape)
    passed=[]
    for i in compatible:
        bind=dict(zip(src,choices[i].tolist()))
        t=rename(donor,bind)
        if (obs.sign*execute(obs.body,apply(t,np.array(w)))==v).all():
            passed.append(i)
    if not passed:
        return fallback,len(choices),0,None
    bind=dict(zip(src,choices[passed[0]].tolist()))
    return rename(donor,bind),len(choices),len(passed),list(bind.items())
