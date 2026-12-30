import sys,time,json,subprocess,hashlib,sqlite3
from collections import Counter
import numpy as np
from experiment import Learner
from induction import induce,decide,posterior
from memory import B,X,apply,execute,fit,compile_vm,Evidence,size,Program
from prepare import load
from exact import solve
from oracle import query

def digest(obj):
    return hashlib.sha256(json.dumps(obj,separators=(',',':')).encode()).hexdigest()

def grade(rows,raw):
    p=subprocess.run([sys.executable,'-IB','fresh.py'],input=json.dumps([raw,rows]),
                     text=True,check=True,capture_output=True)
    return np.array(json.loads(p.stdout))

def investigate(start,common,respond,weights,seed,mode):
    lab=Learner(start,weights,seed,mode)
    stop=False
    bill=0
    for i in range(8):
        event=None
        w=common[i]
        if not stop and mode!='passive':
            event=lab.ask()
            stop=event['stop']
            if not stop:
                w=event['menu'][event['chosen']]
                bill+=1
        y=respond([w])[0].tolist()
        lab.accept(event,w,y)
    t,s=lab.export()
    return lab,t,s,bill

def record(seed,system,variant,weights):
    t0=time.process_time()
    rng=np.random.default_rng(seed)
    fields=rng.choice(10,5,replace=False)
    def read(rows):
        return query(system,variant,fields,rows)
    prefix=[[int(i)]*8 for i in rng.choice(1024,8,replace=False)]
    start=list(zip(prefix,read(prefix).tolist()))
    common=[[0]+w for w in rng.integers(1024,size=(24,7)).tolist()]
    evalrows=rng.integers(1024,size=(96,12)).tolist()
    # Evaluation outputs remain unavailable through all selections.
    later=common[8:]
    paids={}
    clocks={}
    artifacts={}
    trees={}
    results={}
    def emit(tag,t,tape,intervention='live',ref=None):
        data=Evidence(tape)
        w,y=zip(*tape)
        addr=apply(t,np.array(w))
        sign=fit(data.body,addr,y)
        raw=compile_vm(data.body,t,sign,intervention)
        if ref is not None:
            assert raw==ref
        artifacts[tag]=raw
        trees[tag]=t
    for mode in ('live','blind','vote','cut','passive'):
        s=time.process_time()
        lab,t,raw,bill=investigate(start,common,read,weights,seed+500,mode)
        clocks[mode]=time.process_time()-s
        paids[mode]=dict(events=lab.events,bill=bill,work=dict(lab.ledger))
        if mode=='live':
            early=lab.obs.tape[:]
            chosen=t
            original=raw
        emit(mode,t,lab.obs.tape,ref=raw)
    extended=early+list(zip(later,read(later).tolist()))
    ledger={}
    for n,tape in [(16,early),(32,extended)]:
        suffix=str(n)
        emit('fixed'+suffix,0,tape)
        emit('lock'+suffix,chosen,tape,ref=original)
        emit('cutedge'+suffix,chosen,tape,'cut')
        emit('sham'+suffix,chosen,tape,'sham')
        emit('restore'+suffix,chosen,tape,ref=original)
        for mode in ('cold','reverse','gini','random','minimum','trained','staged'):
            s=time.process_time()
            data=Evidence(tape[:8])
            rest=tape[8:]
            if mode=='reverse':
                rest=list(reversed(rest))
            for w,y in rest:
                data.observe(w,y)
            x,y=data.labels()
            k=mode+suffix
            count=Counter()
            if mode=='minimum':
                t=solve(x,y,count)
            elif mode=='gini':
                t=induce(x,y,ledger=count)
            elif mode=='trained':
                t=induce(x,y,weights[0],ledger=count)
            else:
                other=Learner(start,weights,seed+500,'random' if mode=='random' else 'live')
                for w,v in rest:
                    if mode in ('staged','reverse'):
                        other.accept(None,w,v)
                    else:
                        other.obs.observe(w,v)
                t,_=other.export()
                count=other.ledger
            clocks[k]=time.process_time()-s
            ledger[k]=dict(count)
            emit(k,t,tape)
        assert trees['staged16']==chosen
    # Causal comparison for the last 16. Hold the 16 tape fixed and replace
    # the new receipts with a second copy of that tape.
    lab=Learner(start,weights,seed+500)
    for w,v in early[8:]+early:
        lab.accept(None,w,v)
    t,_=lab.export()
    emit('replay32',t,early+early)
    ledger['replay32']=dict(lab.ledger)
    clocks['before_grade']=time.process_time()-t0
    label=list(dict.fromkeys(artifacts.values()))
    forecasts=grade(evalrows,label)
    truth=read(evalrows)
    for tag,raw in artifacts.items():
        out=forecasts[label.index(raw)]
        results[tag]=[int((out==truth).sum()),int((out==truth).all(1).sum())]
    return dict(seed=seed,system=system,variant=variant,fields=fields.tolist(),
          prefix=start,late=extended[16:],paid=paids,clock=clocks,trees=trees,
          ledger=ledger,digests={k:digest(v) for k,v in artifacts.items()},
          grade=digest(evalrows),truth=digest(truth.tolist()),results=results,deployments=len(label),
          sqlite=sqlite3.sqlite_version)

if __name__=='__main__':
    weights=load()
    for seed in range(int(sys.argv[1]),int(sys.argv[2])):
        for system in ('prior','sum'):
            for variant in ('steady','relabel','switch','range'):
                a=record(seed,system,variant,weights)
                with open(sys.argv[3],'a') as f:
                    print(json.dumps(a,separators=(',',':')),file=f)
                print(seed,system,variant,a['results']['live'],a['results']['minimum32'],
                      a['clock']['before_grade'],flush=True)
