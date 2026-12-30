"""Second and last pressure experiment. Preserve every measured episode."""
import json,time,sys,hashlib,resource
from pathlib import Path
from .pressure_lag import fixture,setup,test,separate
from .pressure_questions import planned
from .pressure_run import deploy,choose_script,cut,fit
from .pressure_live import batch,library
from .chamber import vm,say,PLAIN,responses,check
from .graph import Program
import numpy as np

def timed(f,*args,**kw):
    start=time.process_time()
    result=f(*args,**kw)
    return result,time.process_time()-start

def trial(seed,k,script):
    b,fn,G,j=fixture(seed,k)
    first=setup(seed)
    lab=first
    cases={}
    cold={}
    models={}
    arms={}
    fee={}
    U=test(seed+100000,16)
    for name,kw in [('live',{}),('no_mutation',dict(mutate=False)),('blind',dict(blind=script))]:
        (m,x,y,e,z),fee[name]=timed(planned,seed,b,fn,first,**kw)
        models[name]=m
        arms[name]=x+U
        cases[name]=[x[8:],''.join(str(q) for row in y for q in row),e,z]
        if name=='live':
            replay=dict(zip(map(tuple,x),y))
            check(planned(seed,b,lambda w:replay[tuple(w)],first)==(m,x,y,e,z))
    models['cut'],edge=cut(models['live'])
    models['donor']=((),-1,PLAIN)
    X=arms['live']
    Y=list(map(fn,X))
    budget=250000+sum(t[2] for t in cases['live'][2])
    for n in (16,32):
        for key,limit in [('cold',5),('short',3)]:
            name=key+str(n)
            (models[name],bill,size),fee[name]=timed(batch,b,X[:n],Y[:n],budget,limit)
            cold[name]=[bill,size]
        name='fixed'+str(n)
        (models[name],cold[name]),fee[name]=timed(library,b,X[:n],Y[:n])
        if not cold['short'+str(n)][1]:models['short'+str(n)]=models[name]
    V=test(seed+300000,12)
    for x in arms.values():
        check(len(set(map(tuple,x+V)))==44 and len(x)==32 and all(len(w)==32 for w in x))
    unique=list(dict.fromkeys(tuple(w) for x in [*arms.values(),V] for w in x))
    index={u:i for i,u in enumerate(unique)}
    loc=lambda x:[index[tuple(w)] for w in x]
    ref=np.array(list(map(fn,unique)))
    graphs={name:vm(b,m) for name,m in models.items()}
    if edge:
        i,e,v,t=edge
        r=json.loads(graphs['cut'])
        g=json.loads(graphs['live'])
        (node,)=[s for s,z in zip(r['nodes'],g['nodes']) if s!=z]
        check(node[0]=='gather' and node[2][i*3+e]==t)
        node[2][i*3+e]=v
        check(Program(r).dump()==graphs['live'])
    progs=list(dict.fromkeys(graphs.values()))
    outputs=dict(zip(progs,np.array(deploy(progs,unique))))
    grades={}
    proof={}
    for name,m in models.items():
        p=outputs[graphs[name]]
        check(np.array_equal(p,say(m,unique)+responses([b],unique)[0]))
        g=grades[name]={}
        for n in (16,32):
            if name.endswith(str(48-n)):continue
            u=loc(arms.get(name,X)[:n])
            head=fit(p[u],ref[u])
            hit=int((np.array(head)[p[loc(V)]]==ref[loc(V)]).sum())
            key=graphs[name],tuple(head)
            if key not in proof:
                w=separate(G,j,k,m,head,b)
                if w:
                    v=Program.load(graphs[name]).run([i for q in w for i in (q%256,q//256)])[1::2]
                    check([head[r] for r in v]!=fn(w))
                proof[key]=w
            g[n]=[hit,head,proof[key]]
    hashes={n:hashlib.sha256(s.encode()).hexdigest() for n,s in graphs.items()}
    return dict(arms=cases,programs=models,hashes=hashes,distinct=len(progs),grades=grades,edge=edge,
                budget=budget,cold=cold,cpu=fee)

def run(seed):
    start=time.process_time()
    cpu=lambda sum_=resource.RUSAGE_CHILDREN:(lambda r:r.ru_stime+r.ru_utime)(resource.getrusage(sum_))
    c=cpu()
    script,scores=choose_script(seed)
    cases={k:trial(seed,k,script) for k in ('confirm','retry','lag','keep','reverse')}
    check(len({d['arms']['live'][1][:352] for d in list(cases.values())[:3]})==1)
    return dict(seed=seed,script=script,scores=scores,jobs=cases,parent=time.process_time()-start,child=cpu()-c)

if __name__=='__main__':
    root=Path(sys.argv[1])
    root.mkdir()
    for seed in range(*map(int,sys.argv[2:])):
        d=run(seed)
        with (root/f'{seed}.json').open('x') as f:print(json.dumps(d,separators=(',',':')),file=f)
        print(seed,d['parent'],d['child'],[z['grades']['live'][16][2] for z in d['jobs'].values()],flush=True)
