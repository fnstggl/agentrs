"""Compressed incidence search on a schedule selected by earlier measurements.

The expansion and canonicalization rules are specific to this problem.
The native proposal and representative selection reuse the structure
of the earlier compression challenge.
"""
from collections import Counter
from functools import lru_cache
import ctypes as ct
import math
import os

import numpy as np

ROOT=[[],[7],[7]*10]
FRONT=[0,1,2,4,8,16]
ORDER=FRONT+[i for i in range(24) if i not in FRONT]
CONTROL=[[0,1] for _ in range(24)]
# High load of type zero, different small loads on the five one-bit job types.
LANE=[5]+[8*i+i-1 for i in range(1,6)]
CAP=200000
SAMPLES=640


def physical(word):
    return [ORDER[t//8]*8+t%8 for t in word]


def symbolic(word):
    return [ORDER.index(t//8)*8+t%8 for t in word]


def decode(row):
    assignment=[None]*24
    for i,t in enumerate(row.tolist()):
        assignment[ORDER[i]]=[t%8,t//8]
    return assignment


def time_of(kind,pairs,bit,word):
    clock=[0]*8
    for token in word:
        j,t=divmod(token,8)
        d=t+1
        if kind=='Handoff':
            a,b=pairs[j]
            clock[a]+=d
            clock[b]=max(clock[a],clock[b])+d
        elif kind=='Coupled':
            a,b=pairs[j]
            clock[a]=clock[b]=max(clock[a],clock[b])+2*d
        else:
            a=(j>>bit)&1 if kind=='Lane' else 0
            clock[a]+=2*d
    return max(clock)


@lru_cache(1)
def native():
    lib=ct.CDLL(os.environ['MAKESPAN_CHALLENGE_LIB'])
    i,p=ct.c_int,ct.c_void_p
    lib.makespan_buy.argtypes=[i,p,i,i,p,i,p,i,p,p]
    lib.makespan_pick.argtypes=[i,p,i,p,p,i,p,p,p,p,i]
    lib.makespan_filter.argtypes=[i,p,i,p,i,p]
    lib.makespan_buy.restype=lib.makespan_pick.restype=lib.makespan_filter.restype=None
    return lib


def ptr(a):
    return a.ctypes.data


def orient(y):
    return [u if y[0]>0 else -u for u in y]


def meter(counts,y):
    a=np.asarray(counts,float)
    b=np.asarray(y,float)
    t=a-a.mean()
    slope=(t@(b-b.mean())+1)/(t@t+1)
    return float(b.mean()-slope*a.mean()),float(slope)


def first(y):
    return 'Handoff' if orient(y)[2]-orient(y)[0]<135 else 'Coupled'


def choices(ordered,u,marks):
    # u used labels. A set bit denotes the second member of a pair
    # first introduced together and still indistinguishable.
    for a in range(min(8,u+1)):
        if not ordered and marks>>a&1:
            continue
        for b in range(min(8,u+1+int(a==u))):
            if a==b or (not ordered and a>b):
                continue
            child=marks
            if not ordered:
                if marks>>b&1 and a+1!=b:
                    continue
                if a==u:
                    child|=1<<b
                else:
                    if a+1!=b:
                        child&=~(1<<(a+1))
                    child&=~(1<<(b+1))
            yield a+8*b,max(u,a+1,b+1),child


@lru_cache(2)
def catalog(ordered):
    size=np.zeros((9,256),np.uint8)
    detail=np.zeros((9,256,56,3),np.uint8)
    weight=np.zeros_like(size,np.int64)
    for u in range(9):
        for q in range(1 if ordered else 2**u):
            if q&1 or q&(q>>1):
                continue
            bank=list(choices(ordered,u,q))
            size[u,q]=len(bank)
            detail[u,q,:len(bank)]=bank
            weight[u,q]=math.perm(8,u)//(2**q.bit_count())
    return size,detail,weight


@lru_cache(None)
def extensions(ordered,u,twins,remaining):
    if not remaining:
        return 1
    return sum(extensions(ordered,a,b,remaining-1) for _,a,b in choices(ordered,u,twins))


def structural(ordered,info,remaining):
    keys,mults=np.unique(info[:,0].astype(int)*256+info[:,1],return_counts=True)
    return sum(int(n)*extensions(ordered,int(t//256),int(t%256),remaining)
               for n,t in zip(mults,keys))


def conflict_signatures(table):
    # Equality of these signatures implies equality on every schedule
    # for Coupled. Handoff uses the full canonical incidence instead.
    i,j=np.triu_indices(24,1)
    a,b=table[:,i],table[:,j]
    return np.packbits((a%8==b%8)|(a//8==b%8)|(a%8==b//8)|(a//8==b//8),axis=1)


def evaluated(ordered,table,word):
    if not 0<=len(word)<=10 or any(type(t) is not int or not 0<=t<192 for t in word):
        raise ValueError('trace')
    answer=np.empty(len(table),np.int32)
    v=np.array(word,np.int32)
    native().makespan_filter(int(ordered),ptr(table),len(table),ptr(v),len(v),ptr(answer))
    return answer


class Bank:
    def __init__(self,kind,y):
        self.kind=kind
        self.directed=int(kind=='Handoff')
        self.tab=np.zeros((1,24),np.uint8)
        self.info=np.zeros((1,2),np.uint8)
        self.choices,self.lookup,self.weight=catalog(self.directed)
        self.m=0
        self.counts=[0,16,88 if self.directed else 160]
        self.cost=meter(self.counts,orient(y))
        self.work=Counter()
        self.peak=1
        self.control=[] if self.directed else [('Lane',j) for j in range(5)]+[
            ('Serial' if y[0]>0 else 'Invert',0)]

    def expand(self):
        while self.m<24:
            labels=self.info[:,0],self.info[:,1]
            sizes=self.choices[labels]
            ends=np.cumsum(sizes,dtype=np.int64)
            total=int(ends[-1])
            self.work['expansion_profiles']+=len(sizes)
            if total>CAP:
                self.work['deferred_arcs']+=total
                break
            p=np.repeat(np.arange(len(sizes)),sizes)
            j=np.arange(total)-(ends-sizes)[p]
            child=self.lookup[self.info[p,0],self.info[p,1],j]
            self.tab=self.tab[p]
            self.tab[:,self.m]=child[:,0]
            self.info=child[:,1:].copy()
            self.m+=1
            self.peak=max(self.peak,total)
            self.work.update(introductions=1,materialized_arcs=total)
        w=self.weight[self.info[:,0],self.info[:,1]]
        self.prob=w/w.sum()

    def buy(self,index):
        if index==3 and not self.directed:
            return LANE.copy(),dict(role='profile')
        same=len(self.tab)==1
        if not self.directed and self.m==24 and 1<len(self.tab)<=1024:
            flags=conflict_signatures(self.tab)
            same=bool(np.all(flags==flags[0]))
            self.work['signature_comparisons']+=276*len(flags)
        if same or (self.control and index>=9):
            return ([7]*10 if index%2 else []),dict(role='calibrate')
        rng=np.random.default_rng(712003+index)
        if len(self.tab)<=SAMPLES and self.m==24 and np.all(self.prob==self.prob[0]):
            selection=self.tab
        else:
            selection=self.tab[rng.choice(len(self.tab),size=SAMPLES,p=self.prob)]
        word=np.empty(10,np.int32)
        bill=np.empty(7,np.int64)
        native().makespan_buy(self.directed,ptr(selection),len(selection),self.m,
            ptr(self.tab),len(self.tab),ptr(self.prob),44191+index,ptr(word),ptr(bill))
        self.work.update(dict(zip(('random','mutations','null_mutations','duplicate_elite',
                         'reranked','schedule_predictions','relation_tests'),bill.tolist())))
        self.work['design_samples']+=len(selection)
        return word.tolist(),dict(role='adaptive',work=bill.tolist(),sample=len(selection))

    def consume(self,word,y):
        if any(t//8>=self.m for t in word):
            raise ValueError('unintroduced type')
        pred=evaluated(self.directed,self.tab,word)
        mass=np.bincount(pred,weights=self.prob,minlength=161)
        options=np.flatnonzero(mass>0)
        a,b=self.cost
        obs=orient(y)
        error=abs(obs[-1]-(a+b*options))
        chosen=int(options[error.argmin()])
        self.work['profile_predictions']+=len(self.control)
        self.control=[(k,h) for k,h in self.control if
                      time_of(k,CONTROL,h,physical(word))==chosen]
        keep=pred==chosen
        self.tab=self.tab[keep]
        self.info=self.info[keep]
        self.counts.append(chosen)
        self.cost=meter(self.counts,obs)
        self.work.update(filter_predictions=len(pred),discarded=len(pred)-len(self.tab),
                         refits=1,warning=int(error.min()>.42))
        p=mass[options]
        return dict(introduced=self.m,before=len(pred),after=len(self.tab),controls=len(self.control),
                    outcomes=len(p),entropy=float(-p@np.log2(p)),assigned=chosen,
                    mass=float(mass[chosen]),deviation=float(error.min()),head=list(self.cost))

    def summary(self):
        orbit=int(self.weight[self.info[:,0],self.info[:,1]].sum())
        worlds=orbit*56**(24-self.m)*(1 if self.directed else 2**self.m)
        canonical=structural(self.directed,self.info,24-self.m)
        distinct=None
        sig=0
        if self.directed:
            distinct=canonical
        elif self.m==24 and len(self.tab)<=8192:
            distinct=len(set(map(bytes,conflict_signatures(self.tab))))
            sig=276*len(self.tab)
        return dict(**self.work,peak=self.peak,introduced=self.m,survivors=len(self.tab),
                    canonical=canonical,behaviors=distinct,analysis_comparisons=sig,
                    labeled_worlds=worlds,conditional=True,retained=self.tab.nbytes+self.info.nbytes,
                    controls=len(self.control))

    def pick(self,words):
        if self.m==24 and len(self.tab)==1:
            return decode(self.tab[0])
        rng=np.random.default_rng(392019)
        indices=rng.choice(len(self.tab),size=1024,p=self.prob)
        rows=self.tab[indices].copy()
        if self.m<24:
            fresh=rng.integers(56,size=(len(rows),24-self.m))
            x,y=fresh//7,fresh%7
            y+=y>=x
            if not self.directed:
                x,y=np.minimum(x,y),np.maximum(x,y)
            rows[:,self.m:]=x+8*y
        design=rng.integers(192,size=(320,24),dtype=np.int32)
        sizes=rng.integers(14,21,size=len(design),dtype=np.int32)
        plan=np.zeros((len(words),11),np.int32)
        counts=np.array(self.counts,np.int32)
        for j,q in enumerate(words):
            plan[j,0]=len(q)
            plan[j,1:1+len(q)]=q
        out=np.empty(24,np.uint8)
        fees=np.empty(8,np.int64)
        native().makespan_pick(self.directed,ptr(rows),len(rows),ptr(design),ptr(sizes),
            len(design),ptr(out),ptr(fees),ptr(plan),ptr(counts),len(words))
        self.work.update(dict(zip(('considered','accepted','synthetic_predictions',
            'medoid_matches','polished_matches','edits','constraint_calls','incompatible'),fees.tolist())))
        self.work.update(samples=len(rows),synthetic_words=len(design),unique_draws=len(set(map(bytes,rows))))
        return decode(out)


def probe(ask):
    x=[];y=[];events=[]
    def submit(word):
        response=float(ask(word.copy()))
        if not math.isfinite(response):
            raise ValueError('price')
        y.append(response)
        x.append(word)
    for q in ROOT:
        events.append(dict(role='commission',word=q.copy(),prior=len(x)))
        submit(q.copy())
    kind=first(y)
    state=Bank(kind,y)
    for i in range(3,32):
        state.expand()
        word,event=state.buy(i)
        order=physical(word)
        submit(order)
        events.append(dict(**event,word=order,prior=i,**state.consume(word,y)))
    n=sum(map(len,x))
    duration=sum(1+t%8 for w in x for t in w)
    return dict(x=x,y=y,events=events,work=dict(**state.summary(),selected_family=kind,jobs=n,
                actions=n+64,readings=32,settings=2*n,duration=duration))


def fit(x,y):
    if len(x)!=len(y) or len(x) not in (16,32) or x[:3]!=ROOT:
        raise ValueError('requires challenge schedule')
    if not np.isfinite(np.asarray(y,float)).all() or np.asarray(y).shape!=(len(x),):
        raise ValueError('prices')
    if any(type(q) is not list or len(q)>10 or any(type(t) is not int or not 0<=t<192
           for t in q) for q in x):
        raise ValueError('not legal')
    kind=first(y)
    state=Bank(kind,y[:3])
    words=list(map(symbolic,x))
    for i in range(3,len(x)):
        state.expand()
        state.consume(words[i],y[:i+1])
    state.expand()
    if state.control:
        kind,bit=state.control[0]
        pairs=[t.copy() for t in CONTROL]
    else:
        bit=0
        pairs=state.pick(words)
    return kind,pairs,bit,dict(**state.summary(),decoded=state.counts)
