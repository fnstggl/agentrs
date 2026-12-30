"""Last camera study. Use observations only to fit each deployment."""
import json,time,resource,sys
from pathlib import Path
import numpy as np
from .optics_host import make
from .optics_trial import buy,run
from .quotient import Bank,algebra,geometry,refit,emit,meet,learn,check
from .ray_policy import investigate,deploy
from .rays import fit,compile_affine

def experiment(memory,first,read,seed):
    old,bank=map(Bank,algebra(memory))
    g=meet(*memory)
    t=[time.process_time()]
    live,trace,status,work=investigate(g,bank,first,read)
    t.append(time.process_time())
    # Branch just before first purchase which challenges the compact class.
    at=next((8+j for j,v in enumerate(trace) if v[1]=='challenge'),len(live))
    passive=live[:at]
    for x in np.random.default_rng(seed+731).permutation(512).tolist():
        if len(passive)==32:break
        if x not in dict(passive):passive.append((x,read(x)))
    t.append(time.process_time())
    prior,_,_=buy(bank,old,first,read,'live')
    blind,_,_=buy(bank,old,first,read,'blind')
    check(prior[:at]==live[:at])
    t.append(time.process_time())
    data=dict(live=live,passive=passive,prior=prior,blind=blind)
    programs={}
    modes={}
    body=None
    for n in [16,32]:
        evidence=live[:n]
        for arm,rows in data.items():
            p,mode=deploy(g,rows[:n])
            if body is None:body=p.ops[:-1]
            check(body==p.ops[:-1])
            programs[arm+str(n)]=p.dump()
            modes[arm+str(n)]=mode
        # Rebuild from the learned partitions and complete transcript.
        cold=meet(*tuple(tuple(x) for x in json.loads(json.dumps(memory))))
        q=deploy(cold,[evidence[0],*reversed(evidence[1:])])[0]
        check(q.dump()==programs['live'+str(n)])
        programs['restart'+str(n)]=q.dump()
        raw=geometry(g)
        programs['compact'+str(n)]=emit(raw,refit(raw,evidence)).dump()
        cut=deploy(g,evidence,True)[0]
        check(sum(i!=j for i,j in zip(q.ops,cut.ops))==1)
        programs['cut'+str(n)]=cut.dump()
        programs['restored'+str(n)]=deploy(g,evidence)[0].dump()
        check(programs['restored'+str(n)]==q.dump())
    programs['replay32']=deploy(g,live[:16]*2)[0].dump()
    check(programs['replay32']==programs['live16'])
    t.append(time.process_time())
    return programs,dict(data=data,at=at,work=work,trace=trace,status=status,modes=modes,
                         cpu=np.diff(t).tolist(),groups=g)

def grade(programs,r,y):
    u=list(dict.fromkeys(programs.values()))
    pred=dict(zip(u,run(u,[[j] for j in range(512)])))
    mask=set(range(512))
    for rows in r['data'].values():
        check(len(rows)==len(dict(rows))<=32)
        mask.difference_update(dict(rows))
    r['vm']=len(u)
    r['denominator']=len(mask)
    r['scores']={}
    for k,p in programs.items():
        bad={i for i,v in enumerate(pred[p]) if v!=y[i]}
        r['scores'][k]=[len(bad&mask),len(bad)]
    return r

def history(seed):
    episodes,first,cases,perm=make(seed)
    mem,errors,_=learn(episodes)
    # Swap a physical corner and center, after practice.
    a,b=perm[0],perm[4]
    ix=np.arange(512)
    different=((ix>>a)^(ix>>b))&1
    cases['rewired']=cases['stress'][ix^(different*((1<<a)+(1<<b)))]
    jobs={}
    for name,y in cases.items():
        p,r=experiment(mem,first,lambda j:int(y[j]),seed)
        jobs[name]=grade(p,r,y)
    return dict(seed=seed,episodes=episodes,memory=mem,errors=errors,perm=perm,jobs=jobs)

if __name__=='__main__':
    start=time.perf_counter()
    for k in range(int(sys.argv[2]),int(sys.argv[3])):
        h=history(k)
        with (Path(sys.argv[1])/f'{k}.json').open('x') as f:
            print(json.dumps(h,separators=(',',':')),file=f)
        print(k,round(time.perf_counter()-start,3),flush=True)
    print('CPU RSS parent and children',[(r.ru_utime+r.ru_stime,r.ru_maxrss) for r in
          map(resource.getrusage,[resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN])])
