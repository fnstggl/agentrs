"""Run from evidence/ with python -m pool_lab.screen. Only development data."""
import json,sys,subprocess,time
from pathlib import Path
from random import Random
from .route import (offers,acquire,rebuild,pick,CANDIDATES,BASE,artifact,matrix)
from .slots import digest,Program,check,discover,normalize,emit,separate
from .device import trial,setup,KINDS,goals

D=Path(__file__).resolve().parent
CHILD=D.parent/'residual_lab'/'multibit_child.py'
# Privileged, conventional policy written independently of discovered code.
LRU=((3,0,1),(0,1,2),(1,0,2),(2,0,1))

def deploy(graphs,examples,qs):
    task=json.dumps([graphs,examples,qs])
    result=json.loads(subprocess.check_output([sys.executable,'-I','-S','-B',str(CHILD)],input=task.encode()))
    for name,g in graphs.items():
        import hashlib
        check(result[name][0]==hashlib.sha256(g.encode()).hexdigest())
    return result

def armrow(seed,kind,V,K,law):
    private=setup(seed,kind)
    qs=goals(seed)
    def ask(w):return trial(w,*private)
    t=time.process_time_ns()
    states,logs,hist=acquire(V,ask)
    elapsed=time.process_time_ns()-t
    words=offers()
    examples=[(words[i],y) for i,y in hist]
    position=states[16]['index']
    rng=Random(9000+seed)
    old=artifact(BASE,law)
    h=normalize(private[0])
    target=CANDIDATES.index((h,int(private[1])))
    oracle=emit(LRU,h,private[1])
    fixed=artifact(position,law)
    out={}
    for n in (16,32):
        t=time.process_time_ns()
        cold=rebuild(K,hist[:n])
        index=pick(K,cold)
        coldtime=time.process_time_ns()-t
        pooled=rebuild(V,sorted(hist[:n]))
        pi=pick(V,pooled)
        check(pi==states[n]['index'] and target in pooled)
        arms=dict(live=fixed,known=artifact(index,LRU),pooled=artifact(pi,law),
                  fixed=old,random=artifact(int(rng.choice(cold)),law),oracle=oracle,
                  late=artifact(states[n]['index'],law),frozen24=artifact(states[min(24,n)]['index'],law))
        # Destroy association with observations beyond the common eight.
        labels=[y for _,y in hist[8:n]]
        rng.shuffle(labels)
        fake=hist[:8]+[(i,y) for (i,_),y in zip(hist[8:n],labels)]
        ids=rebuild(V,fake)
        arms['shuffled']=artifact(pick(V,ids) if len(ids) else BASE,law)
        seen={}
        for name,g in arms.items():seen.setdefault(g,name)
        child=deploy({a:g for g,a in seen.items()},examples[:n],qs)
        out[n]=dict(index=index,cold_cpu_ns=coldtime,n_candidates=len(cold),
                    deploy={a:child[seen[g]] for a,g in arms.items()})
    check(out[16]['deploy']['live'][0]==out[32]['deploy']['live'][0])
    truth=sum(ask(w)<<i for i,w in enumerate(qs))
    for n,v in out.items():
        v['correct']={a:len(qs)-(p[2]^truth).bit_count() for a,p in v['deploy'].items()}
        check(v['correct']['oracle']==len(qs))
    def collision(g):
        vm=Program.load(g)
        seen={}
        for i,(w,y) in enumerate(examples,1):
            key=vm.run(w)[-1]
            if key in seen and seen[key][1]!=y:return [seen[key][0],i]
            seen[key]=i,y
    return dict(seed=seed,kind=kind,target=target,truth=truth,qs=digest(qs),cpu_ns=elapsed,
                states=states,logs=logs,old_collision=collision(old),new_collision=collision(fixed),out=out)

def prepare():
    law,bill=discover(lambda w:trial(w,(0,),False,0,'memo'))
    check(separate(law,LRU) is None)
    V,learned=matrix(offers(),law)
    K,prior=matrix(offers(),None)
    check((K==V).all())
    return law,V,K,dict(law=law,bill=bill,learned_steps=learned,prior_steps=prior,
           partition_count=len(CANDIDATES),probes=len(V),all_votes=int(V.size))
if __name__=='__main__':
    start=time.process_time_ns()
    law,V,K,rec=prepare()
    print(json.dumps(dict(rec,setup_cpu_ns=time.process_time_ns()-start)),flush=True)
    for seed in range(101,113):
        for kind in KINDS:
            print(json.dumps(armrow(seed,kind,V,K,law),separators=(',',':')),flush=True)
