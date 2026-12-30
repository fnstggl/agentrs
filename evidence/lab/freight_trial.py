"""One caller for buyers, live freeze, cuts, fresh fits and cold reconstructions."""
import sys,json,time,resource
from pathlib import Path
import numpy as np
from . import antichain as a
from .freight import transfer,propose,classify,compile_body,address,fresh,emit,intervention
from .freight_host import world
from .optics_trial import run
from .graph import check

def digest(s):
    return compile_body(classify(s)[0])

def step(s,prior,mode):
    j,stats=propose(s,prior,mode)
    if j is None:return None,None
    if stats[0]=='check':
        # The inherited hypothesis predicts positive. A version with
        # donor constraints removed predicts negative on this check.
        q=a.consistent((),s.rows)
        check(not q.lo[j] and s.lo[j])
    else:
        check(not s.lo[j] and s.hi[j])
    return j,stats

def buy(base,first,read,prior,mode):
    rows=[(j,read(j)) for j in first]
    s=a.consistent(base,rows)
    trace=[]
    frozen=None
    if mode=='blind':
        # Entire plan depends only on calibration, conditioning on a
        # world which keeps the old behavior. Fill any remaining slots.
        p=a.render(base)
        z=a.consistent(base,[(j,int(p[j])) for j in first])
        plan=[]
        for _ in range(24):
            j,_=step(z,prior,'active')
            if j is None:j=next(k for k in range(256) if k not in dict(z.rows))
            plan.append(j)
            z.observe(j,int(p[j]))
    for t in range(8,32):
        if t==16:frozen=digest(s)
        if mode=='blind':
            j,stats=plan[t-8],['blind']
        else:
            j,stats=step(s,prior,mode)
            if j is None:break
        trace.append(stats)
        check(j not in dict(rows))
        y=read(j)
        rows.append((j,y))
        s.observe(j,y^rows[0][1])
    if frozen is None:frozen=digest(s)
    check(len(rows)==32 or np.array_equal(s.lo,s.hi))
    return rows,trace,frozen,s.cost

def point(base,rows):
    s=a.consistent(base,rows)
    return a.freeze(a.induce(s))

def program(body,rows):
    return emit(body,fresh(body,rows)).dump()

def trial(base,first,read,prior):
    panels={}
    records={}
    costs={}
    saved={}
    for name in ['active','blind','proof','cover','flat']:
        t=time.process_time()
        v=prior if name!='flat' else np.ones(9)
        rows,trace,raw,ops=buy(base,first,read,v,name)
        costs[name]=[time.process_time()-t,ops]
        records[name]=rows
        saved[name]=raw
        if name=='active':log=trace
        for n in (16,32):
            panels[name+str(n)]=program(raw,rows[:n])
    live=records['active']
    prior_y=a.render(base)
    frozen=saved['active']
    positive=[j for j,b in live[:16] if (b^live[0][1]) and not prior_y[j]]
    # Commissioning includes the blank with the same old activity as
    # each positive witness and the opposite observed answer.
    if positive:
        cut,patch=intervention(frozen,positive[0])
        t=json.loads(cut)
        k,b,v=patch
        t[-1][k][b]=v
        restored=json.dumps(t,separators=(',',':'))
        check(frozen==restored)
    else:
        cut,patch,restored=frozen,None,frozen
    greedy16=point(base,live[:16])
    old=a.freeze(base)
    raw=compile_body(np.arange(256))
    for n in (16,32):
        tag=str(n)
        r=live[:n]
        h=fresh(frozen,r)
        panels['cut'+tag]=emit(cut,h).dump()
        panels['restore'+tag]=program(restored,r)
        check(panels['restore'+tag]==panels['active'+tag])
        panels['old'+tag]=a.emit(old,a.fit(old,r)).dump()
        panels['point'+tag]=a.emit(greedy16,a.fit(greedy16,r)).dump()
        t=time.process_time()
        restart=a.consistent(base,[r[0],*reversed(r[1:])])
        cold=digest(restart)
        panels['cold'+tag]=program(cold,r)
        costs['cold'+tag]=[time.process_time()-t,restart.cost]
        if n==16:check(cold==frozen)
        g=point(base,r)
        panels['small'+tag]=a.emit(g,a.fit(g,r)).dump()
        # Same inherited causes as the live learner when confirmed.
        # A full individual-address graph can propagate every positive.
        # Only actual paid labels are needed after mandatory checks.
        check(all(any(y^r[0][1] and x&c==x for x,y in r) for c in restart.base))
        panels['raw'+tag]=program(raw,r)
        panels['replay'+tag]=program(frozen,live[:16]*(n//16))
    return panels,dict(rows=records,log=log,cost=costs,body=frozen,patch=patch,
                       witness=positive,terms=json.loads(greedy16),base=base)

def evaluate(panels,record,target):
    # Subprocess per physical case. No host calls from the VM.
    unique=list(dict.fromkeys(panels.values()))
    p=dict(zip(unique,run(unique,[[j] for j in range(256)])))
    observed=set(x for rows in record['rows'].values() for x,_ in rows)
    mask=np.array([j not in observed for j in range(256)])
    changed=target!=(a.render(record['base'])^target[0])
    scores={}
    for key,artifact in panels.items():
        err=p[artifact]!=target
        scores[key]=[int(err[mask].sum()),int(err.sum()),int(err[changed].sum())]
    for tag in ['16','32']:
        check(p[panels['active'+tag]]==p[panels['restore'+tag]])
    check(p[panels['active16']]==p[panels['replay32']])
    ids=address(record['body'])
    n=np.bincount(ids)
    pos=np.bincount(ids,weights=target)
    record.update(scores=scores,den=int(mask.sum()),different=int(changed.sum()),vm=len(unique),
                  unavoidable=int(np.minimum(pos,n-pos).sum()),heads=len(n),
                  bytes=[len(panels[k+'16']) for k in ['active','point','raw','old']])
    return record

def history(seed):
    start=time.process_time()
    targets,first,order,i,j=world(seed)
    prior,hist,calls,work=transfer(seed)
    base,seen,bill=a.practice(lambda x:int(targets['keep'][x]))
    pre=time.process_time()-start
    jobs={}
    for key,truth in targets.items():
        panels,data=trial(base,first,lambda x:int(truth[x]),prior)
        jobs[key]=evaluate(panels,data,truth)
    return dict(seed=seed,order=order,i=i,j=j,hist=hist,calls=calls,work=work,
                calibration=seen,prep=pre,cal_work=bill,jobs=jobs)

if __name__=='__main__':
    start=time.perf_counter()
    for seed in range(int(sys.argv[2]),int(sys.argv[3])):
        data=history(seed)
        with (Path(sys.argv[1])/f'{seed}.json').open('x') as f:
            print(json.dumps(data,separators=(',',':')),file=f)
        print(seed,round(time.perf_counter()-start,3),flush=True)
    print('CPU RSS parent and children',[(r.ru_utime+r.ru_stime,r.ru_maxrss) for r in
          map(resource.getrusage,[resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN])])
