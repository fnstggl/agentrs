"""Read public trials and freeze candidates before scoring or later purchases."""
from pathlib import Path
import json
import resource
import time
from lab.graph import check
from work.route import digest,canonical,commit_once
from .device import cases,port,OPENING
from .conventional import stream,disagreement,freeze

BUYERS=('uniform','dispute','fixed','adaptive')


def investigate(submit,schedule,tape,engine='sat',paid=()):
    rows=[]
    actions=[]
    fitted={}
    for j in range(32):
        stamp={}
        if paid:
            u,keys,_=paid[j]
        elif j<2:
            u,keys=OPENING[j]
        elif schedule=='uniform':
            u,keys=tape[j-2]
        elif schedule=='dispute':
            (u,keys),stamp=disagreement(tuple(rows),tape[j-2])
        else:
            from .coverage import fixed,design
            check(schedule in ('fixed','adaptive'))
            if schedule=='adaptive':
                (u,keys),stamp=design(tuple(rows))
            else:
                u,keys=fixed(tuple(rows))
        actions.append(dict(forecast=stamp,pre=digest(canonical([u,keys,stamp]))))
        ys=submit(u,keys) if not paid else paid[j][2]
        rows.append((u,keys,ys))
        if j in (15,31):
            fitted[j+1]=freeze(tuple(rows),engine)
    return rows,actions,fitted


def restore(rows):
    return [(u,tuple(x),tuple(y)) for u,x,y in rows]


def cost(start,wall):
    return dict(cpu=time.process_time()-start,wall=time.monotonic()-wall,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def capture(source,group,category,schedule,engine):
    submit,log=port(cases(group)[category])
    tape=stream(394320+group,30,4)
    stem=f'{group}-{category}-{schedule}'
    base=source/(stem+'-sat.json')
    paid=() if engine=='sat' else restore(json.loads(base.read_bytes())[0]['rows'])
    start=time.process_time()
    wall=time.monotonic()
    rows,actions,fitted=investigate(submit,schedule,tape,engine,paid)
    check(rows==(paid if paid else log))
    rec=dict(rows=rows,actions=actions,fit=fitted,kind=engine,
             fresh=0 if paid else len(log))
    return rec,cost(start,wall)


def run(source,schedules,engine,limit=None,groups=range(8)):
    source.mkdir(exist_ok=True,parents=True)
    count=0
    for buy in schedules:
        deps=['acquire','device','conventional','dynamics','shuttle_sat']
        if engine!='sat' or buy in ('adaptive','fixed'):
            deps+=['coverage']
        if engine=='factor':
            deps+=['factor']
        files=['shuttle/'+p+'.py' for p in deps]+['lab/shuttle.py','bookflow/compile.py',
                         'lab/graph.py','shuttle/plan.md','shuttle/search.md']
        commit_once(source/(buy+'-'+engine+'.key'),canonical({p:digest(Path(p).read_bytes()) for p in files}))
        for g in groups:
            for k in cases(g):
                name=f'{g}-{k}-{buy}-{engine}'
                f=source/(name+'.json')
                if f.exists():
                    continue
                body=capture(source,g,k,buy,engine)
                commit_once(f,canonical(body))
                print(name,round(body[1]['cpu'],3),flush=True)
                count+=1
                if count==limit:
                    return


if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('buyers',nargs='+',choices=BUYERS)
    p.add_argument('--limit',type=int)
    p.add_argument('--engine',choices=('factor','sat'),default='sat')
    p.add_argument('--groups',nargs='+',type=int,default=list(range(8)))
    v=p.parse_args()
    run(v.out,v.buyers,v.engine,v.limit,v.groups)
