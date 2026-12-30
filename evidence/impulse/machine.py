"""Identify a finite response from scalar totals. No host access."""
import itertools,json,random
from functools import lru_cache
from collections import Counter
import numpy as np

BLANK=192

def require(x):
    if not x: raise ValueError('inconsistent transcript')

def counts(w,horizon):
    a=[0]*(1<<horizon)
    state=0
    for b in w:
        if b:a[state]+=1
        state=(2*state+b)&(len(a)-1)
    return tuple(a)

def minimize(rule):
    # Partition histories by next output and equivalence of future transitions.
    n=len(rule)
    require(n>0 and n&(n-1)==0 and rule[0]==1 and set(rule)<={0,1})
    classes=[0]*n
    while True:
        ids={}
        sig=[(v,classes[2*i%n],classes[(2*i+1)%n]) for i,v in enumerate(rule)]
        new=[ids.setdefault(s,len(ids)) for s in sig]
        if classes==new:break
        classes=new
    return tuple((a,b,v) for v,a,b in ids)

def response(machine,bits):
    state=total=0
    for x in bits:
        a,b,v=machine[state]
        total+=v*x
        state=b if x else a
    return total

def anchor(column,depth):
    # Solve for a covering subset of a column. Every possible center
    # has a hit. The last anchor is implicit when the rest all miss.
    sites=next(c for m in range(1,13) for c in itertools.combinations(range(12),m)
               if all(any(abs(i-j)<=1 for i in c) for j in range(12)))
    points=tuple(12*column+j for j in sites)
    w=[]
    for j,t in enumerate(points[:-1]):
        w.extend(([t]+[BLANK]*depth)*(1<<j))
    require(len(w)<=32)
    return points,tuple(w+[BLANK]*(32-len(w)))

def decode(points,value):
    require(0<=value<(1<<(len(points)-1)))
    return next((x for i,x in enumerate(points) if value>>i&1),points[-1])

@lru_cache(None)
def designs(depth):
    rng=random.Random(73002)
    offers={}
    for i in range(2500):
        rate=rng.uniform(.15,.95)
        w=tuple(int(rng.random()<rate) for j in range(32))
        offers.setdefault(counts(w,depth),w)
    rules=[(1,)+b for b in itertools.product((0,1),repeat=(1<<depth)-1)]
    return rules,tuple(offers.values()),np.asarray(rules,dtype=np.int16)@np.array(list(offers),dtype=np.int16).T

@lru_cache(None)
def split(depth,idx):
    rules,words,p=designs(depth)
    # Minimize maximum remaining class, then expected survivors under a
    # uniform prior. Do not inspect the response until prediction is committed.
    v=p[list(idx)]
    num=v.shape[1]
    h=np.bincount((v.astype(np.int64)+33*np.arange(num)).ravel(),minlength=33*num).reshape(num,33)
    j=int(np.lexsort(((h*h).sum(1),h.max(1)))[0])
    require(h[j].max()<len(idx))
    return words[j],tuple(map(int,v[:,j])),num

def identify(pay,depth=3,column=0):
    pts,first=anchor(column,depth)
    value=pay(first,dict(stage='locate',possible=list(range(1<<(len(pts)-1)))))
    site=decode(pts,value)
    rules,_,_=designs(depth)
    idx=tuple(range(len(rules)))
    while len(idx)>1:
        w,values,n=split(depth,idx)
        question=tuple(site if x else BLANK for x in w)
        reply=pay(question,dict(stage='distinguish',alive=idx,forecasts=values,options=n))
        idx=tuple(i for i,v in zip(idx,values) if v==reply)
        require(idx)
    return minimize(rules[idx[0]]),site

def graph(machine,field):
    # Field describes one spatial mask. Only one previous inferred
    # state and a running total. Never tabulate complete questions.
    require(len(field)==192 and set(field)<={0,1})
    nodes=[]
    def add(*args):
        nodes.append(list(args))
        return len(nodes)-1
    x=add('input')
    hit=add('gather',x,list(map(int,field))+[0])
    if len(machine)==1:
        signal=hit
    else:
        state=add('read',1)
        key=add('combine',add('affine',state,2,0),hit)
        nxt=add('gather',key,[n for a,b,v in machine for n in (a,b)])
        add('write',1,nxt)
        signal=add('gather',key,[n for a,b,v in machine for n in (0,v)])
    out=add('combine',add('read',0),signal)
    add('write',0,out)
    return json.dumps(dict(initial=[0]*(1+(len(machine)>1)),nodes=nodes,out=out),separators=(',',':'),sort_keys=True)
