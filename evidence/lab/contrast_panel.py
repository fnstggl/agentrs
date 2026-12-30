"""Acquisition and actual serialized VM execution. Separate verifier regrades the bills."""
import json,sys,time,resource,subprocess
from pathlib import Path
from .contrast import acquire,batch,deploy,cut
from .contrast_host import make,KINDS
from .propagation_host import goals
from .propagation_trial import buy
from .graph import check,Program

CHILD="""import json,sys
from graph import Program
graphs,words=json.load(sys.stdin)
def run(raw):
    p=Program.load(raw)
    return [p.run(x+[0])[-1] for x in words]
print(json.dumps([run(raw) for raw in graphs]))
"""

def run(programs,words):
    # Read only the VM source into a fresh interpreter with no study modules.
    src=Path(__file__).with_name('graph.py').read_text().split("if __name__")[0]
    code=src+'\n'+CHILD.replace('from graph import Program','')
    return json.loads(subprocess.run([sys.executable,'-I','-S','-c',code],
                     input=json.dumps([programs,words]),capture_output=True,text=True,check=True).stdout)

def replay(rows):
    answers=dict(rows)
    graph,r,t=acquire(answers.__getitem__)
    check(r==rows)
    return graph,t

def trial(seed,k):
    ask=make(seed,k)
    t=time.process_time()
    graph,rows,events=acquire(ask)
    live_cpu=time.process_time()-t
    t=time.process_time()
    blind,pre,_=acquire(ask,True)
    blind_cpu=time.process_time()-t
    a,old,_,_=buy(ask)
    check(rows[:8]==pre[:8]==old[:8])
    check(all(len(set(x for x,y in r))==len(r)==32 for r in (rows,pre,old)))
    again,ev=replay(rows)
    check(graph==again and events==ev)
    questions=goals(seed)
    answers=list(map(ask,questions))
    jobs={}
    raw={}
    for n in (16,32):
        t=time.process_time()
        cold=batch(rows[:n])
        cost=time.process_time()-t
        chosen=dict(live=(graph,rows),blind=(blind,pre),restart=(cold,rows),
                    pulses=((a,()),old),fixed=(((1,),()),rows),no_context=((graph[0],()),rows))
        scores={}
        for name,(g,r) in chosen.items():
            p,h=deploy(g,r[:n])
            scores[name]=dict(g=g,h=h)
            raw[n,name]=p.dump()
            if name=='live':
                check(deploy((g[0],g[1]),r[:n])[0].dump()==p.dump())
                raw[n,'sever']=cut(p).dump()
                raw[n,'restore']=deploy(again,r[:n])[0].dump()
                check(raw[n,'restore']==p.dump())
        jobs[n]=dict(scores=scores,cold_cpu=cost)
    unique=list(dict.fromkeys(raw.values()))
    preds=dict(zip(unique,run(unique,questions),strict=True))
    for (n,name),src in raw.items():
        ys=preds[src]
        jobs[n]['scores'].setdefault(name,{}).update(correct=sum(y==z for y,z in zip(ys,answers)),
            error=sum(abs(y-z) for y,z in zip(ys,answers)),bytes=len(src))
    return dict(kind=k,live_cpu=live_cpu,blind_cpu=blind_cpu,trace=events,
                rows=dict(live=rows,blind=pre,pulses=old),jobs=jobs,unique=len(unique))

if __name__=='__main__':
    seed=int(sys.argv[1])
    t=time.monotonic()
    records=[trial(seed,k) for k in KINDS]
    stats=resource.getrusage(resource.RUSAGE_CHILDREN)
    out=dict(seed=seed,seconds=time.monotonic()-t,child_cpu=stats.ru_utime+stats.ru_stime,
             parent_cpu=time.process_time(),records=records)
    with open(sys.argv[2],'x') as f:
        print(json.dumps(out,separators=(',',':')),file=f)
