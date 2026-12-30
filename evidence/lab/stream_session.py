"""One stream, one executable graph. Both live and batch paths start from the same source."""
from collections import Counter
from random import Random
from time import process_time_ns
import numpy as np
from .stream_synth import (walk,fit,initial,update,complete,compile_roles,offers,
                           order,choose,price)
from .run import digest
from .export import compile_table
from .propose import apply

WIDTH=32

def randoms(seed,n,L):
    rng=Random(seed)
    return [tuple(rng.choices(range(4),k=L)) for _ in range(n)]

def predict(m,w):
    g,y=m
    return [y[i] for i in walk(g,w)]

def propose(b,pool,bind=True):
    return compile_roles(len(b),complete(b,pool[0]),bind)[0] if pool else list(map(list,b))

def train(samples,blind=False):
    """Regress actual post-refit improvement using only practice trajectories."""
    start=process_time_ns()
    cost=Counter()
    log=[]
    for i,(base,first,ask) in enumerate(samples):
        b,h=initial(base,first)
        val=[(w,ask(w)[-1]) for w in randoms(12+i,48,10)]
        cost.update(practice_prefix=8,practice_validation=48)
        pool=[h]
        data=list(first)
        for j in range(3):
            if not pool:
                break
            def quality(u,d):
                g=propose(b,u)
                labels=fit(g,d)
                cost['validation_steps']+=480
                return sum(predict((g,labels),w)[-1]==z for w,z in val)/len(val)
            before=quality(pool,data)
            W,F,X=offers(b,[h] if blind else pool,[w for w,_ in data],Random(f'train/{i}/{j}'),cost,
                         first if blind else data)
            results=[]
            for q in (0,1,5,11,22,31):
                row=(W[q],ask(W[q]))
                after=update(b,pool,[row],WIDTH,cost)
                cost['practice_counterfactual']+=1
                log.append((X[q],quality(after,data+[row])-before))
                results.append((after,row))
            pool,row=results[i%len(results)]
            data.append(row)
    x,y=map(np.asarray,zip(*log))
    coefs=np.linalg.solve(x.T@x+.3*np.eye(x.shape[1]),x.T@y)
    cost['cpu_ns']=process_time_ns()-start
    return dict(weights=coefs.tolist(),bill=dict(cost),targets=log)

def run(base,first,query,seed,weights,mode='live'):
    start=process_time_ns()
    cost=Counter()
    b,h=initial(base,first)
    data=list(first)
    events=[]
    pool=[h]
    passive=randoms(f'passive/{seed}',8,10)
    stop=(mode=='passive')
    for i in range(8):
        w=passive[i]
        if not stop and (pool or mode=='blind'):
            panel=[h] if mode=='blind' else pool
            W,F,x=offers(b,panel,[a for a,_ in data],Random(f'buy/{seed}/{i}'),cost,
                         first if mode=='blind' else None if mode=='no_challenge' else data)
            j,event=choose(weights,W,F,x,mode)
            event.update(step=i,prior=digest(data),panel=digest(panel))
            events.append(event)
            if j is None:
                cost['passive']+=1
                stop=True
            else:
                w=W[j]
                cost['paid']+=1
        else:
            cost['passive']+=1
        y=query(w)
        data.append((w,y))
        if pool:
            pool=update(b,pool,[(w,y)],WIDTH,cost)
        if not pool and not cost['reopen']:
            cost['reopen']+=1
            pool=update(b,[h],order(data[8:],'shuffle',seed),4*WIDTH,cost)
    t=propose(b,pool)
    cost.update(cpu_ns=process_time_ns()-start,rows=16,letters=sum(len(w) for w,y in data))
    return t,data,dict(cost),events,dict(winner=pool[0] if pool else None,
                        score=price(b,pool[0]) if pool else None,survivors=len(pool))

def cold(base,data,seed,mode='diverse',width=WIDTH,bind=True):
    start=process_time_ns()
    b,h=initial(base,data[:8])
    cost=Counter()
    pool=[h]
    ordered=order(data[8:],mode,seed)
    for i,r in enumerate(ordered):
        if pool:
            pool=update(b,pool,[r],width,cost,bind)
        if not pool and not cost['reopen']:
            cost['reopen']+=1
            pool=update(b,[h],order(ordered[:i+1],'shuffle',seed),max(width,4*WIDTH),cost,bind)
    t=propose(b,pool,bind)
    cost['cpu_ns']=process_time_ns()-start
    return t,dict(cost)

def serialize(source,t):
    """Replay through typed D03 tokens. First encounter order ensures every
    new row has an incoming edge from an already addressable state."""
    m=source
    events=[]
    def push(z):
        nonlocal m
        m=apply(m,z)
        events.append(z)
    for u in range(len(source['graph']),len(t)):
        s,a=next((s,a) for s in range(u) for a,v in enumerate(t[s]) if v==u)
        push(['state',s,a,0,*(v if v<=u else 0 for v in t[u]),'end'])
    for s,row in enumerate(t):
        for a,v in enumerate(row):
            if v!=m['graph'][s][a]:
                push(['edge',s,a,v,'end'])
    assert m['graph']==t
    return events

def build(base,live,data):
    tokens=serialize(base,live)
    model=base
    for e in tokens:
        model=apply(model,e)
    assert model['graph']==live
    edge=None
    cut=[row[:] for row in live]
    if tokens:
        s,a=tokens[0][1:3]
        new=base['graph'][s][a]
        edge=[s,a,live[s][a],new]
        cut[s][a]=new
    return tokens,dict(live=live,cut=cut,restored=model['graph']),edge

def deploy(t,data):
    return compile_table(t,fit(t,data)).dump()
