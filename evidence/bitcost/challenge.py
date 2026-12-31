"""Canonical balanced-partition search for the interference buyer's paid tapes."""
from collections import Counter
import ctypes as ct
from functools import lru_cache
import math
import os

import numpy as np

OPEN=[[],[15],[15,0]*5]
CAP=120000
SAMPLES=512
CONTROL=[i%6 for i in range(36)]
DYNAMIC=('Delta','Trend')
FACT=[math.factorial(i) for i in range(37)]
COMPONENT=np.array(FACT[:7],float)


@lru_cache(1)
def native():
    lib=ct.CDLL(os.environ['BITCOST_CHALLENGE_LIB'])
    i,p=ct.c_int,ct.c_void_p
    lib.bitcost_buy.argtypes=[i,p,i,i,p,i,p,i,p,p]
    lib.bitcost_pick.argtypes=[i,p,i,p,p,i,p,p,p,p,i]
    lib.bitcost_filter.argtypes=[i,p,i,p,i,p]
    for f in (lib.bitcost_buy,lib.bitcost_pick,lib.bitcost_filter):
        f.restype=None
    return lib


def ptr(a):
    return a.ctypes.data


def values(kind,center,w,word):
    last=[0]*6
    before=[0]*6
    cost=0
    for token in word:
        j,u=divmod(token,16)
        c=w[j]
        expected=(last[c] if kind=='Delta' else 2*last[c]-before[c]
                  if kind=='Trend' else center)
        cost+=1+2*abs(u-expected).bit_length()
        before[c],last[c]=last[c],u
    return cost


def meter(counts,y):
    a=np.asarray(counts,float)
    z=np.asarray(y,float)
    x=a-a.mean()
    b=(x@(z-z.mean())+1)/(x@x+1)
    return float(z.mean()-b*a.mean()),float(b)


def loss(counts,y):
    # Exact least-squares profile over the rectangle, including the four edges.
    x,z=np.asarray(counts,float),np.asarray(y,float)
    u=x-x.mean()
    t=float(np.clip(u@(z-z.mean())/(u@u),.9,1.1))
    b=float(np.clip(z.mean()-t*x.mean(),24,40))
    options=[(b,t)]
    for a in (24,40):
        options.append((a,float(np.clip(x@(z-a)/(x@x),.9,1.1))))
    for s in (.9,1.1):
        options.append((float(np.clip(z.mean()-s*x.mean(),24,40)),s))
    return min(float(((z-a-s*x)**2).sum()) for a,s in options)


def orient(y):
    return [u*(1 if y[0]>0 else -1) for u in y]


def choose(x,y,dynamic,bill):
    options=[]
    for c in range(16):
        tag='Level' if c else ('Raw' if y[0]>0 else 'Reverse')
        counts=[values(tag,c,CONTROL,w) for w in x]
        options.append((loss(counts,orient(y)),tag,c))
    if dynamic:
        for k,q,z in zip(DYNAMIC,(90,108),(18,26)):
            options.append((loss([0,9,q,z][:len(y)],orient(y)),k,0))
        if len(y)==3:
            delta,trend=options[-2][0],options[-1][0]
            static=min(v[0] for v in options[:-2])
            bill['guard']=int(abs(min(delta,trend)-static)<.18 or
                              abs(delta-trend)<.18 and min(delta,trend)<static)
    bill['meter_profiles']+=len(options)
    best=min(options)
    return best[1:]


def weight(left,m):
    # All members with the same nonempty prefix participate equally.
    active=(left<6).sum(axis=1)
    return FACT[36-m]/(COMPONENT[left].prod(axis=1)*COMPONENT[6-active])


def count_worlds(left,m):
    hist=Counter(map(tuple,left.tolist()))
    return sum(n*(FACT[36-m]//(math.factorial(row.count(6))*
                 math.prod(FACT[r] for r in row))) for row,n in hist.items())


class Bank:
    def __init__(self,kind,y):
        self.trend=int(kind=='Trend')
        self.tab=np.zeros((1,36),np.uint8)
        self.left=np.full((1,6),6,np.uint8)
        self.m=0
        self.cost=[0,9,108 if self.trend else 90]
        self.meter=meter(self.cost,orient(y))
        self.work=Counter()
        self.peak=1

    def expand(self):
        while self.m<36:
            vacancy=self.left>0
            new=self.left==6
            choices=vacancy & ((~new)|(np.cumsum(new,axis=1)==1))
            kids=int(choices.sum())
            self.work['examined_arcs']+=choices.size
            if kids>CAP:
                self.work['deferred_arcs']+=kids
                break
            p,h=np.nonzero(choices)
            self.tab=self.tab[p]
            self.tab[:,self.m]=h
            self.left=self.left[p]
            self.left[np.arange(len(h)),h]-=1
            self.m+=1
            self.peak=max(self.peak,len(h))
            self.work.update(introductions=1,materialized_arcs=kids)
        w=weight(self.left,self.m)
        self.prob=np.ascontiguousarray(w/w.sum(),dtype=float)

    def buy(self,index):
        if len(self.tab)==1:
            return ([15,0]*5 if index%2 else []),dict(role='calibrate')
        rng=np.random.default_rng(810802+index)
        if len(self.tab)<=SAMPLES and self.m==36:
            selection=self.tab
        else:
            selection=self.tab[rng.choice(len(self.tab),size=SAMPLES,p=self.prob)]
        result=np.empty(10,np.int32)
        costs=np.empty(7,np.int64)
        native().bitcost_buy(self.trend,ptr(selection),len(selection),self.m,ptr(self.tab),
            len(self.tab),ptr(self.prob),33019+index,ptr(result),ptr(costs))
        self.work.update(dict(zip(('initial','mutants','null_mutants','duplicate_elite',
            'reranked','word_predictions','pair_tests'),costs.tolist())))
        self.work['sampled_for_design']+=len(selection)
        return result.tolist(),dict(role='query',sample=len(selection),work=costs.tolist())

    def consume(self,word,y):
        if len(word)>10 or any(type(t) is not int or not 0<=t<16*self.m for t in word):
            raise ValueError('outside canonical prefix')
        answer=np.empty(len(self.tab),np.int32)
        v=np.asarray(word,np.int32)
        native().bitcost_filter(self.trend,ptr(self.tab),len(self.tab),ptr(v),len(word),ptr(answer))
        mass=np.bincount(answer,weights=self.prob,minlength=111)
        options=np.flatnonzero(mass>0)
        a,b=self.meter
        price=orient(y)[-1]
        # Full support conditional on the selected integer observations.
        delta=np.abs(a+b*options-price)
        selected=int(options[delta.argmin()])
        keep=answer==selected
        self.tab=self.tab[keep]
        self.left=self.left[keep]
        self.cost.append(selected)
        self.meter=meter(self.cost,orient(y))
        self.work.update(filtered=len(answer),discarded=len(answer)-len(self.tab),
                         refits=1,filter_margins=int(delta.min()>.8))
        q=mass[options]
        return dict(channels=self.m,before=len(answer),after=len(self.tab),levels=len(options),
                    entropy=float(-(q@np.log2(q))),assigned=selected,mass=float(mass[selected]),
                    deviation=float(delta.min()),meter=list(self.meter))

    def summary(self):
        return dict(**self.work,peak=self.peak,channels=self.m,retained=len(self.tab),
                    worlds=count_worlds(self.left,self.m),conditional=True,
                    tables=self.tab.nbytes+self.left.nbytes)

    def complete(self,x):
        # Fill all unobserved channels by uniformly permuting the free
        # slots. Further first-occurrence renaming is unnecessary for costs.
        if self.m==36 and len(self.tab)==1:
            return self.tab[0].tolist()
        rng=np.random.default_rng(770338)
        if self.m==36 and len(self.tab)<=1024:
            rows=self.tab.copy()
        else:
            ix=rng.choice(len(self.tab),1024,p=self.prob)
            rows=self.tab[ix]
            for j,capacity in enumerate(self.left[ix]):
                rows[j,self.m:]=rng.permutation(np.repeat(np.arange(6),capacity))
        words=rng.integers(0,576,size=(256,24),dtype=np.int32)
        sizes=rng.integers(18,25,size=len(words),dtype=np.int32)
        out=np.zeros(36,np.uint8)
        costs=np.empty(8,np.int64)
        observed=np.zeros((len(x),11),np.int32)
        counts=np.array(self.cost,np.int32)
        for j,q in enumerate(x):
            observed[j,0]=len(q)
            observed[j,1:1+len(q)]=q
        native().bitcost_pick(self.trend,ptr(rows),len(rows),ptr(words),ptr(sizes),
                              len(words),ptr(out),ptr(costs),ptr(observed),ptr(counts),len(x))
        self.work.update(dict(zip(('considered','accepted','synthetic_predictions',
                          'medoid_matches','polished_matches','swaps','constraint_calls','incompatible'),costs.tolist())))
        self.work.update(samples=len(rows),design_words=len(words),unique_draws=len(set(map(bytes,rows))))
        return out.tolist()


def probe(ask):
    x=[]; y=[]; events=[]; bill=Counter()
    def take(word):
        value=float(ask(word.copy()))
        if not math.isfinite(value):
            raise ValueError('reply')
        x.append(word.copy()); y.append(value)
    for word in OPEN:
        events.append(dict(role='commission',prior=len(y),word=word))
        take(word)
    kind,_=choose(x,y,True,bill)
    if bill['guard']:
        q=[15]*10
        events.append(dict(role='separate',prior=len(y),word=q))
        take(q)
        kind,_=choose(x,y,True,bill)
    if kind not in DYNAMIC:
        for i in range(32-len(x)):
            q=[i%16]*10
            events.append(dict(role='constant',prior=len(y),word=q))
            take(q)
    else:
        search=Bank(kind,y[:3])
        if len(x)==4:
            search.expand()
            events[-1].update(search.consume(x[3],y))
        for i in range(len(x),32):
            search.expand()
            q,event=search.buy(i)
            take(q)
            report=search.consume(q,y)
            events.append(dict(**event,word=q,prior=i,**report))
        bill.update(search.summary())
    pulses=sum(map(len,x))
    return dict(x=x,y=y,events=events,work=dict(**bill,commissioned=kind,
                actions=64+pulses,readings=32,settings=2*pulses))


def fit(x,y):
    if len(x)!=len(y) or len(y) not in (16,32) or x[:3]!=OPEN:
        raise ValueError('requires the registered adaptive prefixes')
    if any(type(q) is not list or len(q)>10 or
           any(type(t) is not int or not 0<=t<576 for t in q) for q in x):
        raise ValueError('illegal trace')
    if np.asarray(y).shape!=(len(x),) or not np.isfinite(np.asarray(y,float)).all():
        raise ValueError('replies')
    bill=Counter()
    kind,_=choose(x[:3],y[:3],True,bill)
    if bill['guard']:
        if x[3]!=[15]*10:
            raise ValueError('missing separation')
        kind,_=choose(x[:4],y[:4],True,bill)
    if kind not in DYNAMIC:
        law,c=choose(x,y,False,bill)
        return law,CONTROL.copy(),c,dict(bill)
    search=Bank(kind,y[:3])
    for i,word in enumerate(x[3:],3):
        search.expand()
        search.consume(word,y[:i+1])
    search.expand()
    v=search.complete(x)
    bill.update(search.summary())
    return kind,v,0,dict(bill,decoded=search.cost)
