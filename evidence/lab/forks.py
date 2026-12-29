"""Training side only. Use live steps from identical states and grade fresh tables."""
from copy import copy
import numpy as np
from .schema import require
from .worlds.bench import READ,STOP,HOME,press
from .policy import features,investigate
from .reader import Reader
from .judge import grade
from .deploy import Challenge
from .oracle import support
from .worlds.pairs import twins


def clone(box):
    b=copy(box)
    b.observed=set(box.observed)
    return b


def trials(box,first,est,meter):
    v=box.observe()
    require(v.remaining in (1,2))
    rewards={}
    steps=fees=reads=resets=0
    for a in v.legal:
        b=clone(box)
        reader=Reader()
        reader.begin(first)
        if v!=first:
            reader.extend(v,slice(-1,None))
        act=a
        cost=0
        while True:
            post,c=b.step(act)
            cost+=c
            fees+=c
            steps+=1
            reads+=int(act==READ)
            resets+=int(act==HOME)
            reader.extend(post,slice(-1,None))
            if not post.legal:
                break
            values=investigate(est,first,post)
            act=max(values,key=lambda x:(values[x],x==STOP))
        table=reader.export(post)
        b.commit(table)
        rewards[a]=(table,dict(b.cases()),cost)
    meter.add('training',steps=steps,fees=fees,readings=reads,resets=resets,
              calls=len(rewards)+steps,fits=len(rewards),proposals=len(rewards))
    ref,cases,_=rewards[STOP]
    rows=[]
    for a,p in zip(v.legal,v.prices):
        if a==STOP:
            continue
        table,answers,c=rewards[a]
        common=[(x,y) for x,y in cases.items() if x in answers]
        delta=grade(table,common)-grade(ref,common)-(c-p)/1000
        rows.append((features(first,v,a),delta))
    return rows


def visit(box,buyer,meter,rng,forced=None):
    first=box.observe()
    buyer.begin(first)
    rows=trials(box,first,buyer.est,meter)
    recommended=buyer.choose(first)[0].command
    a=forced or (press(int(rng.integers(6))) if rng.random()<.5 else recommended)
    nxt=clone(box)
    post,c=nxt.step(a)
    meter.add('training',steps=1,fees=c,calls=1,readings=int(a==READ),resets=int(a==HOME))
    if post.legal:
        rows+=trials(nxt,first,buyer.est,meter)
    return rows


def practice(seed,w,meter,rounds=4,size=128):
    from .policy import Margins,Buyer
    rng=np.random.default_rng(seed+13)
    est=Margins()
    data=[]
    for r in range(rounds):
        batch=[]
        for j in range(size):
            i=410000000+seed*10000+r*size+j
            pair=twins(i,hidden=bool(rng.integers(2)))
            b=Challenge(pair[int(rng.integers(2))],support(pair),2)
            b.reset()
            batch+=visit(b,Buyer(w,est),meter,rng)
        data.extend(batch)
        est.fit(data)
        meter.add('training',updates=1)
    return est,data
