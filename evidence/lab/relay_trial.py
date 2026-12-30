"""D09 relay experiment. Run from evidence. Only the host grades targets."""
import json
import resource
import sys
from random import Random
from time import perf_counter_ns,process_time_ns
from copy import deepcopy
from .relay import (Bank,learn,orbit,fit,table,export,disconnect,signature,
                    SPACE,traces,run)
from .relay_grow import acquire,restart
from .relay_control import library,universal
from .worlds.relay import gate,past,portable,device,observe,schedule

KINDS=('fork','bridge','alien','keep','relabel','transplant')


def add(prior,g):
    # Only one abstract factor can cross. Forget pin identities, top function,
    # outputs, scores, acquisition policy state and all observations.
    h=prior.copy()
    if isinstance(g,list):
        for child in g[1:]:
            if isinstance(child,list):
                m=min(orbit(child[0]))
                h[m]=h.get(m,0)+1
                break
    return h


def accuracy(g,data,target,mask=SPACE):
    a,b=fit(g,data)
    y=table(g) if (a,b)==(0,1) else SPACE^table(g) if (a,b)==(1,0) else SPACE*a
    return 1-((target^y)&mask).bit_count()/mask.bit_count()


def measured(f,*args):
    t=process_time_ns()
    value=f(*args)
    return value,process_time_ns()-t


def trial(bank,key,i,kind,extra=None):
    target=(portable(key,i,False) if kind=='alien' else
            portable(key,i,True) if kind=='transplant' else device(key,i,kind))
    rng=Random(f"purchase-{key}/{i}")
    seed=rng.randrange(2**31)
    suffix=100000+i if kind=='transplant' else i
    words=schedule(key,suffix)
    initial=[[w,observe(target,w)] for w in words[:8]]
    bill={}
    def shop(mode):
        calls=[]
        def ask(w):
            if len(calls)>=8:
                raise ValueError('overspend')
            y=observe(target,w)
            calls.append([w,y])
            return y
        (g,e,b,first,n,aux),ns=measured(acquire,bank,initial,ask,seed,mode)
        assert len(e)==len(calls) and all(j['word']==d[0] for j,d in zip(e,calls))
        bill[mode]=dict(b,cpu_ns=ns,paid=len(e),passive=8-len(e),left=n)
        # The policy irrevocably stops above. A separate fixed-data grader fills
        # the remaining readout slots. These are paid and NEVER affect selection.
        d=initial+calls
        for j in range(len(e),8):
            w=[rng2.randrange(4) for rng2 in [Random(f'passive-{seed}-{j}')] for _ in range(6)]
            e.append(dict(word=w,passive=True))
            d.append([w,observe(target,w)])
        return g,e,d,first,aux
    g,e,d,first,aux=shop('grow')
    saved=json.dumps(g,separators=(',',':'))
    # Nothing below the freeze can revise the live graph.
    d=d+[[w,observe(target,w)] for w in words[8:]]
    assert len(d)==32
    before=signature(d)
    initial_quality=accuracy(first,initial,target)
    other={}
    for mode in ('plain','blind','cut'):
        graph,_,sample,_,_=shop(mode)
        other[mode]=dict(quality=accuracy(graph,sample,target),
                         late=accuracy(graph,sample+d[16:],target),
                         graph=graph,data=sample[8:])
    cut=disconnect(g)
    restored=deepcopy(cut)
    if isinstance(g,list):
        j=next((q for q in range(1,4) if type(g[q]) is list),1)
        restored[j]=g[j]
    assert restored==g
    common=dict(live=g,cut=cut,restore=restored,no_growth=0,
                random=aux.get('random',0),prefix=first)
    arms,scores,programs,unseen={},{},{},{}
    # Exclude even the contexts used by later measurements from both endpoints.
    mask=SPACE
    for x,_ in traces(d):
        mask&=~(1<<x)
    # Give the cold solver the exact transcript available at stop as well.
    kstop=8+bill['grow']['paid']
    (same,b,_,_),ns=measured(restart,bank,d[:kstop])
    bill['stop_restart']=dict(b,cpu_ns=ns)
    common['stop_restart']=same
    # Independent fixed traces for a bidirectional cross-fit diagnostic.
    (back,b,_,_),ns=measured(restart,bank,d[16:])
    bill['reverse']=dict(b,cpu_ns=ns)
    cross=dict(early_fit_late=accuracy(g,d[16:],target,mask),
               late_fit_early=accuracy(back,d[:16],target,mask),reverse=back)
    early=None
    if extra:
        (univ,b),ns=measured(universal,initial)
        bill['universal8']=dict(b,cpu_ns=ns)
        test=dict(universal=univ)
        for name,mem in dict(own=bank,**extra).items():
            (q,b,_,_),ns=measured(restart,mem,initial)
            bill[name+'8']=dict(b,cpu_ns=ns)
            test[name]=q if b['support'] else univ
        early=dict(arms=test,scores={n:accuracy(q,initial,target) for n,q in test.items()},
                   unseen={n:accuracy(q,initial,target,mask) for n,q in test.items()})
    for k in (16,32):
        a=str(k)
        sample=d[:k]
        (r,b,old,unbiased),ns=measured(restart,bank,sample)
        bill['restart'+a]=dict(b,cpu_ns=ns)
        supported=b['support']
        (univ,b),ns=measured(universal,sample)
        bill['universal'+a]=dict(b,cpu_ns=ns)
        (lib,b),ns=measured(library,bank,sample)
        bill['library'+a]=dict(b,cpu_ns=ns)
        arms[a]=dict(common,restart=r,library=lib,prior_only=old,
                     single_latent=unbiased,universal=univ,backoff=r if supported else univ)
        if k==16:
            frozen=lib
            cold16=r
        arms[a].update(library16=frozen,restart16=cold16)
        if extra:
            for name,alternative in extra.items():
                (alt,b,_,_),ns=measured(restart,alternative,sample)
                bill[name+a]=dict(b,cpu_ns=ns)
                arms[a][name]=alt if b["support"] else univ
        t=process_time_ns()
        programs[a]=export(json.loads(saved),fit(json.loads(saved),sample))
        bill['deploy'+a]=dict(cpu_ns=process_time_ns()-t,
            program_bytes=len(programs[a]),commands=sum(len(w) for w,y in sample))
        scores[a]={name:accuracy(q,sample,target) for name,q in arms[a].items()}
        unseen[a]={name:accuracy(q,sample,target,mask) for name,q in arms[a].items()}
    assert before==signature(d) and json.loads(saved)==g and len(d)==32
    return dict(history=key,i=i,kind=kind,truth=hex(target),data=d,events=e,
                graph=g,cut=cut,restored=restored,arms=arms,programs=programs,
                scores=scores,unseen=unseen,count=mask.bit_count(),work=bill,
                receipt=before,alternatives=other,initial=initial_quality,early=early,cross=cross,
                invented=aux.get('invented',False))


def study(key,n,emit):
    t0,w0=process_time_ns(),perf_counter_ns()
    prior=learn(past(key))
    bank=Bank(prior)
    note=dict(history=key,prior=prior,practice_words=5120,
              practice_commands=20480,cpu_ns=process_time_ns()-t0,
              wirings=len(bank.triples),cache_bytes=sum(
                  v.nbytes for v in (bank.triples,bank.signals,bank.depth)))
    for i in range(n):
        for kind in KINDS[:-1]:
            row=trial(bank,key,i,kind)
            emit(row)
            if kind=='alien':
                earlier=row['graph']
        # Parallel history of equal length. No task truth, no fitted weight
        # and no prior device input identities reach the new learner.
        prior2=portable(key,i,False,True)
        first=[[u,observe(prior2,u)] for u in schedule(key,i)[:8]]
        rival,ev,b,_,_,_=acquire(bank,first,lambda w:observe(prior2,w),
                               Random(f"purchase-{key}/{i}").randrange(2**31))
        enriched=add(prior,earlier)
        crossed=add(prior,rival)
        row=trial(Bank(enriched),key,i,'transplant',dict(
            removed=bank,swapped=Bank(crossed)))
        # Examiner only. Never pass this provenance to the learner.
        actual=min(orbit(gate(Random(f"undocumented-{key}/{i}/False"))))
        used=[min(orbit(x[0])) for x in row['graph'][1:] if type(x) is list] if type(row['graph']) is list else []
        row['handoff']=dict(own=sorted(enriched),other=sorted(crossed),
                            new=sorted(enriched.keys()-prior.keys()),actual=actual,
                            used=used,old=sorted(prior),other_wirings=len(Bank(crossed).triples),
                            own_wirings=len(Bank(enriched).triples),
                            other_graph=rival,other_work=b,other_paid=len(ev))
        emit(row)
    return dict(note,total_cpu_ns=process_time_ns()-t0,total_wall_ns=perf_counter_ns()-w0,
                maxrss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    key,n=map(int,sys.argv[1:3])
    with open(sys.argv[3],'x') as f:
        def emit(row):
            print(json.dumps(row,separators=(',',':')),file=f,flush=True)
        print(json.dumps(study(key,n,emit)))
