from . import antichain as a
from .freight_host import world,route
from .network_roles import ingest,practice_files,weight,support_weights,pick
from .freight import fresh,emit,address,compile_body,intervention,propose
from .freight_trial import digest,program
from .optics_trial import run
import numpy as np
import sys,json,resource,time
from pathlib import Path

def source(seed):
    cases,first,order,i,j=world(seed)
    edges=[(0,1),(1,2),(2,5),(0,3),(3,4),(4,5),(0,j),(8,9)]
    cases['bypass']=np.array([route([edges[v] for v in order],x) for x in range(256)])
    return cases,first,order,i,j

def choose(s,w,t,arm):
    if t>=16 or arm=='proof':
        return propose(s,None,'proof')
    return pick(s,w,'mass')

def buy(base,first,read,w,arm):
    rows=[(x,read(x)) for x in first]
    s=a.consistent(base,rows)
    log=[]
    if arm=='blind':
        sim=a.render(base)
        dummy=a.consistent(base,[(i,int(sim[i])) for i in first])
        fixed=[]
        for t in range(8,32):
            x,_=choose(dummy,w,t,'full')
            if x is None:x=next(k for k in range(256) if k not in dict(dummy.rows))
            fixed.append(x)
            dummy.observe(x,int(sim[x]))
    raw=None
    for t in range(8,32):
        if t==16:raw=digest(s)
        if arm=='blind':
            x=fixed[t-8]
            event=['blind']
        else:
            x,event=choose(s,w,t,arm)
            if x is None:break
        if arm=='full':
            if event[0]=='check':
                a.check(s.lo[x] and not a.consistent((),rows).lo[x])
            else:a.check(s.hi[x] and not s.lo[x])
            log.append(event)
        a.check(x not in dict(rows))
        y=read(x)
        rows.append((x,y))
        s.observe(x,y^rows[0][1])
    a.check(len(rows)==32 or np.array_equal(s.lo,s.hi))
    return rows,(raw if raw else digest(s)),log

def trial(base,first,read,h):
    ws={k:weight(base,h,k) for k in ['full','flat','size','dormant']}
    ws.update(support=support_weights(base,h),proof=None,blind=ws['full'])
    artifacts={}
    rows={}
    result={}
    for key,w in ws.items():
        r,g,log=buy(base,first,read,w,key)
        if key=='full':
            body=g
            result.update(log=log,body=g)
        rows[key]=r
        for n in (16,32):
            artifacts[key+str(n)]=program(g,r[:n])
    r=rows['full']
    prior=a.render(base)
    witnesses=[x for x,y in r[:16] if y!=r[0][1] and not prior[x]]
    cut,patch=intervention(body,witnesses[0]) if witnesses else (body,None)
    for n in (16,32):
        tag=str(n)
        paid=r[:n]
        cold=a.consistent(base,[r[0],*reversed(paid[1:])])
        artifacts['cold'+tag]=program(digest(cold),paid)
        head=fresh(body,paid)
        artifacts['cut'+tag]=emit(cut,head).dump()
        artifacts['restore'+tag]=emit(body,head).dump()
        identity=fresh(compile_body(np.arange(256)),paid)
        artifacts['raw'+tag]=a.Program(dict(initial=[],nodes=[['input'],['gather',0,identity]],out=1)).dump()
        a.check(artifacts['restore'+tag]==artifacts['full'+tag])
        if n==16:a.check(artifacts['cold16']==artifacts['full16'])
    return artifacts,dict(**result,rows=rows,witnesses=witnesses,patch=patch)

def grade(artifacts,d,y,base):
    p=list(dict.fromkeys(artifacts.values()))
    pred=dict(zip(p,run(p,[[x] for x in range(256)])))
    changed=(y^y[0])!=a.render(base)
    mask=np.ones(256,bool)
    for r in d['rows'].values():mask[list(dict(r))]=False
    scores={}
    for name,artifact in artifacts.items():
        failed=pred[artifact]!=y
        key=name[:-2] if name[:-2] in d['rows'] else 'full'
        paid=list(dict(d['rows'][key][:int(name[-2:])]))
        scores[name]=[int(failed.sum()),int(failed[mask].sum()),int(changed[paid].sum()),int(failed[paid].sum())]
        if not key=='cut' and not name.startswith('cut'):a.check(not failed[paid].any())
    d.update(scores=scores,changed=int(changed.sum()),den=int(mask.sum()),vm=len(p))
    return d

def history(seed,h):
    cases,first,order,i,j=source(seed)
    base,donor,bill=a.practice(lambda x:int(cases['keep'][x]))
    jobs={}
    for name,y in cases.items():
        p,d=trial(base,first,lambda x:int(y[x]),h)
        jobs[name]=grade(p,d,y,base)
    return dict(seed=seed,order=order,i=i,j=j,base=base,donor=donor,jobs=jobs)

if __name__=='__main__':
    start=time.perf_counter()
    h,calls=ingest(practice_files())
    print(h,calls,flush=True)
    for k in range(int(sys.argv[2]),int(sys.argv[3])):
        result=history(k,h)
        with (Path(sys.argv[1])/f'{k}.json').open('x') as f:
            print(json.dumps(result,separators=(',',':')),file=f)
        print(k,round(time.perf_counter()-start,3),flush=True)
    print('CPU RSS parent and children',[(r.ru_utime+r.ru_stime,r.ru_maxrss) for r in
          map(resource.getrusage,[resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN])])
