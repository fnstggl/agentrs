"""D05 feasibility, not a promotion panel."""
import time,json,hashlib
import numpy as np
from itertools import product
from panel import circuit,oracle
from splice import Joint,sites,splice,bypass
from lab.graph import Program
from edits import fitted
from separate import HEADS
from dataclasses import asdict

words=list(product(range(16),repeat=2))
prefix=[(x,x) for x in (0,1,2,5,6,7,10,15)]
def method_list():
    with open('rank.json') as f:w=json.load(f)
    with open('practice.jsonl') as f:r=[json.loads(t) for t in f]
    X=np.vstack([np.array(d['features'])-np.mean(d['features'],axis=0) for d in r])
    y=np.concatenate([np.maximum(d['gains'],0.)-np.mean(np.maximum(d['gains'],0.)) for d in r])
    u=np.linalg.solve(X.T@X+np.eye(X.shape[1]),X.T@y)
    return dict(net=w,benefit=u.tolist(),reverse=[-x for x in w],
                random='random',degree='degree',influence='influence',all='all')
def grade(vm,tape,exam,truth):
    slots=np.array([vm.run(w)[-1] for w,y in tape])
    # fresh deterministic majority head at each cap
    head=[int(sum(2*y-1 for a,(_,y) in zip(slots,tape) if a==j)>0) for j in (0,1)]
    m=Program.load(fitted(vm,head).dump())
    return [sum(m.run(w)[-1]==truth[w] for w in exam),len(exam),head]

def fixed(vm,tape,exam,truth):
    return [grade(vm,tape[:n],exam,truth) for n in (16,32)]

def best(a):
    losses=(HEADS[:,a.s[:,a.t]]!=np.array(a.y)).sum(axis=2).min(axis=0)
    return int(losses.argmin()),int(min(losses))

def trace(a):
    j,loss=best(a)
    return dict(graph=a.programs[j].dump(),site=a.provenance[j],err=loss,
                bills=a.bills,transitions=a.transitions,ranking=a.contexts)

def build(p,cap,method,rng):
    return Joint(p,words,method,cap,rng)

def case(name,method,kind,bit,flip,seed):
    # No label is computed until requested. All legal inputs are public.
    read=lambda w:oracle(kind,bit,w,flip)
    t=time.process_time()
    p=circuit(kind)
    cap=len(list(sites(p))) if name=='all' else 5
    a=build(p,cap,method,seed)
    a.seed([(w,read(w)) for w in prefix])
    a.move(read,None,cap)
    while len(a.t)<16 and a.offers[-1].choice.action is not None:
        a.move(read)
    sought=len(a.trace)
    # Continue for the fixed-budget measurement even on unsupported
    # evidence. Track these separately from informative interventions.
    order=np.random.default_rng(seed+477).permutation(len(words)).tolist()
    rest=[i for i in order if i not in a.t]
    while len(a.t)<16:
        w=words[rest.pop(0)]
        a.seed([(w,read(w))])
    live=trace(a)
    pool=[(a.pool[i],y) for i,y in zip(a.t,a.y)]
    q=Program.load(live['graph'])
    live['seconds']=time.process_time()-t
    # Lock precedes every late answer.
    for i in rest[:16]:
        w=words[i]
        pool.append((w,read(w)))
    assert len(set(w for w,y in pool))==len(pool)==32
    competitors={}
    for k,m,n in [('restart',method,16),('end',method,32),('exhaust','all',16),('exhaust32','all',32)]:
        t=time.process_time()
        c=build(p,len(list(sites(p))) if m=='all' else cap,m,seed)
        c.seed(pool[:n])
        c.expand(c.attempts)
        competitors[k]=trace(c)
        competitors[k]['seconds']=time.process_time()-t
    # Grade decisions only after all candidates are locked.
    truth={w:read(w) for w in words}
    exam=sorted(set(words)-set(w for w,y in pool))
    for k,d in competitors.items():
        z=Program.load(d['graph'])
        d['grade']=grade(z,pool[:32 if k.endswith('32') or k=='end' else 16],exam,truth)
    live['grade']=fixed(q,pool,exam,truth)
    hit=[a.provenance[i] for i,column in enumerate(a.columns)
         if any(all(h[x]==truth[w] for x,w in zip(column,words)) for h in HEADS)]
    old=fixed(p,pool,exam,truth)
    cut=bypass(q,live['site'][1]) if live['site'] else q
    sham=json.loads(q.dump())
    sham['nodes'].append(['constant',1])
    return dict(name=name,kind=kind,bit=bit,flip=flip,seed=seed,pool=pool,live=live,hit=hit,
        competitors=competitors,old=old,sought=sought,cut=fixed(cut,pool,exam,truth),
        sham=fixed(Program(sham),pool,exam,truth),offers=[asdict(d) for d in a.offers],
        restored=fixed(Program.load(live['graph']),pool,exam,truth))

if __name__=='__main__':
    for i,kind in enumerate(('overflow','less','pair')):
        for j,(bit,flip) in enumerate([(x,False) for x in range(4)]+[(-1,False),(-1,True)]):
            for name,method in method_list().items():
                print(json.dumps(case(name,method,kind,bit,flip,927+i*100+j),
                                 separators=(',',':')),flush=True)
