"""Directly connect an executable counterfactual to the C08 value policy.
Inputs are paid reset words, proposed experiments and unlabeled goals only.
"""
from .complete import solve
from .distinguish import Program,check,digest
from lab.policy import Margins,investigate,STOP
from lab.schema import View,Goal
from random import Random
from collections import Counter

def predict(raw,words):
    vm=Program.load(raw)
    return tuple(vm.run(list(x))[-1] for x in words)

def build(data,prior,offers,goals,limit=5000,max_states=6):
    """Synthesize a rival that contradicts even a unanimous incumbent.
    Failure to find one is unresolved, never proof of impossibility."""
    seen=dict(data)
    check(len(seen)==len(data) and len(offers)==len(set(offers)) and len(goals)>0)
    check(not set(offers).intersection(seen) and set(offers).isdisjoint(goals))
    check(predict(prior,seen)==tuple(seen.values()))
    base=predict(prior,offers)
    before=predict(prior,goals)
    attempts=[]
    for w,y in zip(offers,base):
        other,bill=solve(data+[(w,1-y)],maximum=max_states,cap=limit)
        attempts.append((other,bill))
    candidates=list(dict.fromkeys([prior]+[g for g,b in attempts if g]))
    alternatives=[predict(g,offers) for g in candidates]
    futures=[predict(g,goals) for g in candidates]
    features=[]
    for i,(g,bill) in enumerate(attempts):
        n=sum(a[i]!=base[i] for a in alternatives)
        impact=sum(x!=y for x,y in zip(before,futures[candidates.index(g)])) if g else 0
        pair=sum(sum(p!=q for p,q in zip(f,before)) for f,a in zip(futures,alternatives) if a[i]!=base[i])
        features.append((('rivals',n),('size',bill.get('states',0)),
                    ('impact',8*impact//len(goals)),('split',8*pair//(len(goals)*len(candidates)))))
    return base,before,attempts,features

def blind(w):
    return (('length',len(w)),('ones',sum(w)),('last',w[-1]),('switch',sum(a!=b for a,b in zip(w,w[1:]))))

def decision(policy,offers,features,attempts,prices):
    eligible=[i for i,(raw,b) in enumerate(attempts) if raw]
    legal=tuple((2,(i,)) for i in eligible)+(STOP,)
    v=View(tuple((i,tuple(w)) for i,w in enumerate(offers)),Goal(0,0),legal,
           tuple(prices[i] for i in eligible)+(0,),max(prices))
    logits=investigate(policy,features,v,lambda x,v,a:x[a[1][0]])
    choice=max(logits,key=lambda a:(logits[a],a==STOP))
    return (None if choice==STOP else choice[1][0]),[logits.get((2,(i,))) for i in range(len(offers))]

def teach(seed,count=256):
    """Sample practice experience, take one random action and grade the
    resulting executable on future goals. No graph label enters training."""
    rng=Random(seed)
    full=[];masked=[];work=Counter()
    for _ in range(count):
        n=rng.randint(2,5)
        T=[[rng.randrange(n) for a in range(2)] for j in range(n)]
        O=[[rng.randrange(2) for a in range(2)] for j in range(n)]
        def answer(w):
            state=0
            for x in w[:-1]:state=T[state][x]
            return O[state][w[-1]]
        words=list(dict.fromkeys(tuple(rng.randrange(2) for _ in range(rng.randint(1,8))) for j in range(60)))
        x,offers,goals=words[:8],words[8:14],words[14:30]
        check(len(goals)==16)
        data=[(w,answer(w)) for w in x]
        raw,bill=solve(data,cap=5000)
        work.update(episodes=1,paid=len(data),calls=bill['calls'])
        if raw is None:
            work.update(abstained=1)
            continue
        base,before,attempts,features=build(data,raw,offers,goals)
        work.update(calls=sum(b['calls'] for g,b in attempts),rejected=sum(not g for g,b in attempts))
        i=rng.randrange(len(offers))
        other=attempts[i][0]
        if not other:continue
        new=raw if answer(offers[i])==base[i] else other
        after=predict(new,goals)
        future=list(map(answer,goals))
        work.update(paid=1+len(goals),trials=1,changed=int(raw!=new))
        reward=sum(int(u==y)-int(v==y) for u,v,y in zip(after,before,future))/len(future)
        full.append((features[i],reward));masked.append((blind(offers[i]),reward))
    return Margins().fit(full),Margins().fit(masked),dict(work)

def research(initial,menu,goals,ask,policies,mode='live',cap=16,price=1):
    """A new label can only enter through ask, after the forecasts are sealed."""
    check(mode in ('live','blind','sever') and 0<len(initial)<=cap and price>=0)
    data=[(tuple(w),y) for w,y in initial]
    raw,bill=solve(data,cap=5000)
    records=[]
    for j in range(cap-len(data)):
        if raw is None:break
        offers=tuple(map(tuple,menu(j)))
        base,before,attempts,features=build(data,raw,offers,goals)
        if mode=='blind':features=list(map(blind,offers))
        if mode=='sever':features=[tuple((key,0) for key,x in f) for f in features]
        i,scores=decision(policies[mode=='blind'],offers,features,attempts,[price]*len(offers))
        event=dict(prior=digest(raw),options=offers,forecasts=base,
                   alternatives=[(digest(g),1-y) if g else None for (g,b),y in zip(attempts,base)],
                   search=[b for g,b in attempts],scores=scores,choice=i,fee=price if i is not None else 0)
        records.append(event)
        if i is None:break
        y=ask(offers[i],event)
        check(type(y) is int and y in (0,1))
        data.append((offers[i],y))
        if y!=base[i]:raw=attempts[i][0]
        check(predict(raw,[w for w,_ in data])==tuple(v for _,v in data))
    return dict(raw=raw,initial=bill,records=records,paid=data)
