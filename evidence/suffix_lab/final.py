"""Second and last development screen. No task tags are passed to the learner."""
from .buyer import initial,policy,acquire,fit,ACTIONS,clock
from .mixed import Solver,strong
from .algebra import infer,cut,sham
from .ordinary import exact,FIX
from .world import oracle,sample,KINDS
from .grade import grade
from lab.merge_transducer import learn,predict
from copy import deepcopy
from pathlib import Path
from random import Random
import json,sys
SOURCES=KINDS+('shift','toggle')

def target(seed,kind):
    if kind in KINDS:return oracle(seed,kind)
    if kind not in SOURCES:raise ValueError(kind)
    weights=Random(f'contributions/{seed}').sample(range(1,16),4)
    def answer(w):
        number=sum(weights[x]<<i for i,x in enumerate(w))
        out=[]
        for i in range(len(w)):
            b=(number>>i)&1
            if kind=='toggle' and i>=2 and (number>>(i-2))&3==3:b^=1
            out.append(b)
        return tuple(out)
    return answer

def prepare(seed,kind):
    t=clock()
    tape=sample(seed)
    f=target(seed,kind)
    rows=[(w,f(w)) for w in tape[:8]]
    m,g,meta=initial(rows)
    return tape,f,rows,m,g,meta,clock()-t

def score(g,W,Y):
    a=[tuple(predict(g,w)) for w in W]
    return dict(whole=sum(z==y for z,y in zip(a,Y)),final=sum(z[-1]==y[-1] for z,y in zip(a,Y)))

def match(m,g,rows,action,tape,f):
    t=clock()
    q=deepcopy(m)
    data,log=acquire(rows,tape,action,f)
    if len(data)>8:
        q.advance(data)
        b,work=learn(data,4)
        h,info=q.select(b)
    else:
        b,work=learn(data,4)
        h,info=q.select(b)
        assert h==g
    assert all(tuple(predict(h,w))==y for w,y in data)
    return dict(paid=data,graph=h,detail=info,search=q.record(),merge=work,
                elapsed=clock()-t,log=log),q

def cold(data):
    t=clock()
    r=list(reversed(data))
    p,c=learn(r,4)
    q=Solver().advance(r)
    g,d=q.select(p)
    return g,dict(detail=d,merge=c,search=q.record(),elapsed=clock()-t)

def run(seed,kind,prep,swap,trained,blind):
    tape,f,rows,m,g,meta,init_ns=prep
    t=clock()
    decision,values=policy(meta,trained)
    choose_ns=clock()-t
    other,blind_values=policy(meta,blind,'blind')
    alt,alt_values=policy(meta,trained,'swapped',swap)
    choices=dict(live=decision,blind=other,swapped=alt,cheap='stop' if m.valid else 'balance',
                 **{a:a for a in ACTIONS})
    arms={}
    for a in ACTIONS:
        rec,q=match(m,g,rows,a,tape,f)
        arms[a]=rec
        if a==decision:retained=q
    selected=arms[decision]
    n=len(selected['paid'])
    data=selected['paid']+[(w,f(w)) for w in tape[n:]]
    if len(set(w for w,y in data))!=32:raise ValueError('duplicate')
    held=selected['graph']
    severed,edge=cut(held,selected['paid'])
    base=dict(held=held,cut=severed,restore=held,sham=sham(held),initial=g,fixed=FIX)
    locked={}
    work={}
    for cap in (16,32):
        d=data[:cap]
        start=clock()
        plain,c=learn(d,4)
        retained.advance(d)
        updated,detail=retained.select(plain)
        restricted,_=retained.select(plain,True)
        update_ns=clock()-start
        rebuild,report=cold(d)
        pilot,stats,_=infer(d)
        start=clock()
        eq,cost=strong(d)
        eq_ns=clock()-start
        locked[cap]=dict(base,rebuild=rebuild,updated=updated,merge=plain,pilot=pilot,
                         equations=eq or plain,unfiltered=restricted)
        work[cap]=dict(restart=report,update=retained.record(),detail=detail,
                       elapsed=update_ns,merge=c,pilot=stats,equations=cost,eq_ns=eq_ns)
        if kind=='integer':locked[cap]['given'],work[cap]['given']=exact(d)
    # Only now can the evaluation host create test labels.
    goals=sample(seed,36,128,'held')
    truth=[f(w) for w in goals]
    for a,r in arms.items():
        r['score']=score(r['graph'],goals,truth)
    fits={}
    for cap in (16,32):
        scores=grade(locked[cap],data[:cap],goals,truth)
        assert scores['held']==scores['restore']
        for name in ('whole','final','bits_right'):
            assert scores['held'][name]==scores['sham'][name]
        fits[cap]=scores
    assert fits[16]['held']['sha']==fits[32]['held']['sha']
    return dict(seed=seed,kind=kind,init=init_ns,choose_ns=choose_ns,meta=meta,
                choices=choices,values=[values,blind_values,alt_values],
                arms=arms,paid=data,graphs=locked,edge=edge,work=work,fits=fits)

if __name__=='__main__':
    with open(Path(__file__).with_name('train.jsonl')) as stream:
        rows=list(map(json.loads,stream))
    assert [(a['seed'],a['kind']) for a in rows]==[(s,k) for s in range(4000,4016) for k in KINDS]
    live=fit(rows,'live')
    blind=fit(rows,'blind')
    for seed in range(5100,5116):
        group=[prepare(seed,k) for k in SOURCES]
        for i,k in enumerate(SOURCES):
            r=run(seed,k,group[i],group[(i+1)%len(group)][5],live,blind)
            print(json.dumps(r,separators=(',',':')),flush=True)
