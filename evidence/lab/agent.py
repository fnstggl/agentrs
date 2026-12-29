"""D08. One-step live graph investigation. Mechanism witness only."""
from copy import deepcopy
from itertools import product
from dataclasses import asdict
import json
from .graph import Program,check
from .export import compile_table,materialize
from .cost import Meter
from .propose import edit
from .posterior import revise,signature
from .refit import choose,forecast,refit
from .dissent import challenge
from .policy import investigate,Margins,STOP
from .schema import View,Goal
from word_agent import deploy_from_arrays
from word_exact import _compare


def witness(token,side):
    a=token
    k=(a+1)%4
    base=dict(graph=[[0]*4],labels=[0])
    row=[int(j==a) for j in range(4)]
    target=dict(graph=[row,[side*x for x in row]],labels=[0,1])
    run=deploy_from_arrays(target['graph'],target['labels'])
    words=[(a,)]+[(a,j) for j in range(4) if j!=a]
    past=[(w,run(w)) for w in words]
    offers=[(k,k),(a,a)]
    goals=list(product(range(4),repeat=3))
    return base,past,offers,goals,run,target


def prepare(base,past,offers,m):
    challenger=challenge([base],past,m,64)
    pool={}
    rejected=[]
    for event in edit(base,past,m,64):
        c=event['candidate']
        if c is None or forecast(c,[w for w,_ in past],m)!=[y for _,y in past]:
            rejected.append(event['tokens'])
            continue
        pool.setdefault(signature(c),c)
    if challenger:
        c=challenger['candidate']
        pool.setdefault(signature(c),c)
    # Preserve keep, noise and scratch in the scoring stage. Here only
    # structures compatible with observations issue the alternative predictions.
    options=list(pool.values()) or [base]
    pred=[forecast(c,offers,m) for c in options]
    return options,list(zip(*pred)),rejected,challenger


def encode(forecasts,v,a):
    group=forecasts[a[1][0]]
    # A supplied permutation-invariant feature. The buyer fits its payoff.
    return (('n',len(group)),('diversity',len(set(group))))


def finish(base,past,options,goal,reply,m):
    future=[] if reply is None else [reply]
    post=revise(base,options[:1],options[1:],future,m,reserve=64)
    feasible=[r for r in post if r['model'] is not None and r['kind']!='noise']
    z=sum(r['p'] for r in feasible)
    records=past+future
    decision=choose([r['model'] for r in feasible],[r['p']/z for r in feasible],
                    [w for w,_ in records],goal,m,43)['simulation']
    final=refit(decision['geometry'],records,m)
    artifact=compile_table(final['graph'],final['labels']).dump()
    return dict(artifact=artifact,size=len(final['graph']),choice=decision,
                posterior=[(r['kind'],r['p']) for r in post])


def port(offers,fee):
    return View(tuple((j,w) for j,w in enumerate(offers)),Goal(0,0),
                tuple((2,(j,)) for j in range(len(offers)))+(STOP,),
                (fee,)*len(offers)+(0,),1)


def deploy(result,words):
    p=Program.load(result['artifact'])
    return [p.run(list(w)+[0])[-1] for w in words]


def train(m):
    rows=[]
    for a in range(3):
        for side in (0,1):
            base,past,offers,goal,run,_=witness(a,side)
            options,groups,_,_=prepare(base,past,offers,m)
            v=port(offers,0)
            def quality(reply):
                artifact=finish(base,past,options,goal,reply,m)
                y=deploy(artifact,goal)
                m.add('training',calls=len(goal),simulations=sum(len(w)+1 for w in goal))
                return sum(x==run(w)[-1] for x,w in zip(y,goal))/len(y)
            initial=quality(None)
            for j,w in enumerate(offers):
                delta=quality((w,run(w)))-initial
                rows.append((encode(groups,v,v.legal[j]),delta))
                m.add('training',steps=1,readings=1,fees=10)
    m.add('training',updates=1)
    return Margins().fit(rows,ridge=.1)


def step(base,past,offers,goal,est,ask,m,emit,cut=False,fee=10):
    options,forecasts,rejected,challenger=prepare(base,past,offers,m)
    v=port(offers,fee)
    signal=[tuple(group[0] for _ in group) for group in forecasts] if cut else forecasts
    logits=investigate(est,signal,v,encode)
    action=max(logits,key=lambda x:(logits[x],x==STOP))
    selected=None if action==STOP else offers[action[1][0]]
    prior=dict(selected=selected,forecasts=forecasts,logits=list(logits.values()),
               candidates=options,rejected=rejected,challenger=challenger)
    emit(deepcopy(prior))
    response=None
    if selected is not None:
        response=tuple(ask(selected))
        m.add('deployment',steps=1,fees=fee,readings=1)
    result=finish(base,past,options,goal,None if response is None else (selected,response),m)
    return dict(**prior,reply=response,**result)


if __name__=='__main__':
    m=Meter()
    est=train(m)
    m.tick('training')
    rows=[]
    for side in (0,1):
        base,past,offers,goal,run,target=witness(3,side)
        for cut in (False,True):
            events=[]
            result=step(base,past,offers,goal,est,run,m,events.append,cut=cut)
            check(len(events)==1)
            export=materialize(Program.load(result['artifact']),result['size'])
            rows.append(dict(side=side,cut=cut,exact=_compare(target,export)['exact'],result=result))
    m.tick('verification')
    print(json.dumps(dict(rows=rows,bill=asdict(m.bill())),indent=2))
