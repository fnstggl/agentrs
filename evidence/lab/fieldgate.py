"""Development test of online versus full-sample search at the same budget."""
from dataclasses import asdict
from collections import Counter
from random import Random
from copy import deepcopy
from time import process_time_ns
import json,sys
import numpy as np
from word_agent import deploy_from_arrays
from word_exact import _compare
from .worlds.patchbay import device
from . import coldmerge
from .retain import Search, fit, predict, proposals, plan, build, replay, unique_order, STAGES, WIDTH
from .cost import Meter
from .export import compile_table,materialize
from .graph import Program,check
from .refit import geometry,refit
from .run import digest


def words(seed,length,n):
    ids=Random((seed+5)*100+length).sample(range(4**length),n)
    return [tuple((j>>(2*i))&3 for i in range(length)) for j in ids]


def world(seed,kind):
    base,hidden=device(seed,kind)
    run=deploy_from_arrays(hidden['graph'],hidden['labels'])
    initial=[(w,run(w)) for w in words(seed,5,8)]
    return base,run,initial,hidden


class Prices:
    def __init__(self,w):
        self.w=w
    def value(self,x):
        return float(x@self.w)


def practice(seed,episodes=32):
    """Acquire a search tie breaker and a value estimate. Use only the public
    traces of a practice recipient, including fresh paid validation probes."""
    xy,utility=[],[]
    meter=Counter()
    start=process_time_ns()
    for j in range(episodes):
        key=43000000+seed*100+j
        base,ask,records,_=world(key,'practice')
        a=Search(base,key).update(records,2)
        val=words(key,8,32)
        gold=np.array([ask(w) for w in val])
        meter.update(practice_starts=1,practice_words=len(records)+len(val),practice_letters=8*5+32*8)
        # Estimate the generalization error of later tied candidates.
        bench=predict(a.s,val,a.bill)
        risk=(bench!=gold[None]).mean((1,2))
        for level in set(a.s.err):
            ix=a.s.err==level
            x=a.s.feat[ix].astype(float)
            y=risk[ix]
            if len(x)>=2:
                xy.extend(zip(x-x.mean(0),y-y.mean()))
        offers=proposals(key,0)
        _,_,values=plan(a,offers,Prices(np.zeros(3)))
        # Trial outcomes are actual new words. Rescore the same candidates
        # and refit the resulting label assignments. No target graph access.
        for u in range(12):
            w=offers[u]
            s=fit(a.bank,records+[(w,ask(w))],base,a.bill)
            b=next(unique_order(s))
            candidate=predict(s.subset([b]),val,a.bill)[0]
            utility.append((values[u],risk[0]-(candidate!=gold).mean()))
            meter.update(practice_words=1,practice_letters=len(w))
        meter.update(a.bill)
    def learn(rows,reg):
        x,y=map(np.asarray,zip(*rows))
        return np.linalg.solve(x.T@x+reg*np.eye(x.shape[1]),x.T@y)
    # Relative strength learned only on score ties, with a weak sparsity cost.
    prior=learn(xy,.1)*50 if xy else np.zeros(7)
    w=learn(utility,.05)
    meter.update(cpu_ns=process_time_ns()-start,updates=2)
    return (prior,Prices(w)),dict(prior=prior.tolist(),prices=w.tolist(),pairs=len(xy),
        value_trials=len(utility),positive=int(sum(y>0 for _,y in utility))),dict(meter)


def online(base,initial,seed,params,ask,mode,fee=1):
    start=process_time_ns()
    prior,est=params
    a=Search(base,seed,None if mode=='plain' else prior)
    data=list(initial)
    events=[]
    frozen=None
    done=False
    for stage,rounds in enumerate(STAGES):
        a.update(data,rounds)
        if stage==len(STAGES)-1:
            break
        if stage==0 and mode=='blind':
            frozen=deepcopy(a)
        for step in range(2):
            t=stage*2+step
            if done:
                continue
            offers=proposals(seed,t)
            if mode=='blind':
                # All forecast values depend on the initial prefix alone.
                frozen.bill=a.bill
            j,event,_=plan(frozen if mode=='blind' else a,offers,
                           Prices(np.array([1.,0.,0.])) if mode=='diverse' else est,
                           fee,mask=mode=='mask')
            if mode=='shuffle' and j is not None:
                j=(j+11)%24
                event['choice']=j
            # Freeze the decision and all alternative forecast digest before asking.
            event.update(turn=t,record=digest(data))
            events.append(event)
            if j is None:
                done=True
                continue
            w=offers[j]
            reply=tuple(ask(w))
            check(len(reply)==len(w)+1)
            data.append((w,reply))
            a.bill.update(words=1,letters=len(w),fee=fee)
            if step==0:
                a.s=fit(a.bank,data,base,a.bill)
        # Equal-data screen: a stop ends discretionary purchases. The host
        # supplies the remaining observations on independent passive words,
        # charging each one. No passive words after an uninterrupted eight.
        while len(data)<8+2*(stage+1):
            w=proposals(seed,len(data)-8)[0]
            data.append((w,tuple(ask(w))))
            a.bill.update(passive=1,letters=len(w),fee=fee)
    check(len(data)==16)
    a.bill.update(cpu_ns=process_time_ns()-start)
    return a.best(),data,events,dict(a.bill)


def restart(base,data,seed,prior,mode):
    start=process_time_ns()
    a=Search(base,seed,prior)
    if mode=='library':
        t=a.library
        s=fit(t,data,base,a.bill)
        ix=next(unique_order(s,prior))
        a.bank=t[[ix]]
        a.bill.update(attempted=len(t),rejected=len(t)-1,accepted=1)
    elif mode=='random':
        for _ in range(sum(STAGES)):
            a.update(data,1)
            # Keep best incumbent. Randomize all other candidate parents.
            a.bank[1:]=a.library[a.rng.integers(len(a.library),size=len(a.bank)-1)]
            a.s=None
    else:
        a.update(data,sum(STAGES)+int(mode=='extra')*2)
    g=a.best()
    a.bill.update(cpu_ns=process_time_ns()-start)
    return g,dict(a.bill)


def quality(current,hidden,horizon=9):
    # Materialize the freshly deserialized interpreter before any grading.
    p=Program.load(compile_table(current['graph'],current['labels']).dump())
    deployed=materialize(p,len(current['labels']))
    check(deployed==current)
    pairs={(0,0):1}
    for _ in range(horizon):
        nxt={}
        for (i,j),n in pairs.items():
            for ij in zip(deployed['graph'][i],hidden['graph'][j]):
                nxt[ij]=nxt.get(ij,0)+n
        pairs=nxt
    hits=sum(n for (i,j),n in pairs.items() if deployed['labels'][i]==hidden['labels'][j])
    return hits/(4**horizon),_compare(hidden,deployed)['exact']


def evaluate(t,data,extra,hidden,meter):
    frozen=geometry(dict(graph=t))
    out=dict(hash=digest(t))
    for k,rows in ((8,data[:8]),(16,data),(32,data+extra)):
        c=refit(frozen,rows,meter)
        check(geometry(c)==frozen)
        out['q'+str(k)],out['e'+str(k)]=quality(c,hidden)
    # q8 above is retrospective, with a geometry chosen on later evidence.
    return out


def run(seed,kind,params,work=True):
    base,ask,initial,hidden=world(seed,kind)
    m=Meter()
    prior,est=params
    t,data,events,bill=online(base,initial,seed,params,ask,'live')
    worklog={'live':bill}
    graphs={'live':(t,data),'fixed':(base['graph'],data)}
    extra_paths={}
    for mode in ('mask','plain','blind','diverse','shuffle'):
        g,z,ev,b=online(base,initial,seed,params,ask,mode)
        graphs[mode]=(g,z)
        extra_paths[mode]=[r['choice'] for r in ev]
        worklog[mode]=b
    # Same acquired evidence for every cold comparison. The same code and
    # proposal seed start at reset. No recipient search state survives.
    for mode in ('restart','extra','library','random','uniform'):
        g,b=restart(base,data,seed,None if mode=='uniform' else prior,mode)
        graphs[mode]=(g,data)
        worklog[mode]=b
    # Matched observed prefixes. Intervention removes the alternatives but
    # keeps the incumbent. Full deletion preserves only the immutable prior.
    for op in ('cache','clear','reconstruct'):
        start=process_time_ns()
        q=Search(base,seed,prior)
        for t0,rounds in enumerate(STAGES):
            if t0 and op!='reconstruct':
                q.bank=q.bank[:1] if op=='cache' else q.library[:1]
                q.s=q.s.subset([0]) if op=='cache' else None
            q.update(data[:8+2*t0],rounds)
            if t0<4 and 2*t0<bill.get('words',0):
                q.s=fit(q.bank,data[:9+2*t0],base,q.bill)
        graphs[op]=(q.best(),data)
        q.bill.update(cpu_ns=process_time_ns()-start)
        worklog[op]=dict(q.bill)
    start=process_time_ns()
    g,b=coldmerge.solve(base,data,seed)
    worklog['merge']=dict(**b,cpu_ns=process_time_ns()-start)
    graphs['merge']=(g,data)
    check(graphs['reconstruct'][0]==t)
    events_edit=build(base,t)
    restored=replay(base,events_edit)
    check(restored==t)
    # Remove the first proposed live binding while leaving all other outgoing
    # edges intact. Fit independently after both the cut and restoration.
    broken=deepcopy(t)
    if events_edit:
        _,s,j,*_=events_edit[0]
        broken[s][j]=base['graph'][s][j]
    graphs.update(edge=(broken,data),restore=(restored,data))
    trace=dict(seed=seed,kind=kind,work=worklog,edits=events_edit,
        path=[z['choice'] for z in events],forecasts=digest(events),observed=digest(data),
        purchases=bill.get('words',0),alternatives=extra_paths,log=events if work else None)
    # Report actual start quality with no use of subsequent acquisitions.
    initial_search=Search(base,seed,prior).update(initial,STAGES[0])
    trace['initial_graph']=initial_search.best()
    trace['initial']=quality(refit(geometry(dict(graph=initial_search.best())),initial,m),hidden)[0]
    worklog['initial']=dict(initial_search.bill)
    extra=[(w,ask(w)) for w in words(seed,7,16)]
    for name,(g,observed) in graphs.items():
        trace[name]=evaluate(g,observed,extra,hidden,m)
    if work:
        trace['graphs']={name:g for name,(g,_) in graphs.items()}
    m.tick('verification')
    trace['verification']=asdict(m.bill())
    return trace
