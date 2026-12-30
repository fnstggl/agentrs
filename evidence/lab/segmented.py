"""Test a learnable reset boundary and reusable maps on hidden contexts.
Infers the memory horizon, transition back to ordinary mode and which latent
states share dynamics. No knowledge of device vocabulary or hidden state IDs.
"""
from collections import Counter,defaultdict
import math
from random import Random
from time import process_time_ns
from .context_graph import basis,solution,Hypothesis
from .run import digest


class Segment(Hypothesis):
    def __init__(self,b,h,end,group,rows,work):
        self.lamps,self.acts,self.trig,self.prior=b
        self.h,self.end,self.group=h,end,group
        self.cache={}
        self.obs=defaultdict(dict)
        self.uncertain={}
        self.score=-.8*h
        # One hypothesis per possible boundary event. None is a shorter program.
        if end is not None:
            self.score-=math.log(4.)
        if group!='share':
            self.score-=math.log(2.)
        for w,y in rows:
            c=()
            for a,x,z in zip(w,y,y[1:]):
                work['evidence_steps']+=1
                i,j=self.lamps.index(x),self.lamps.index(z)
                if self.obs[self.address(c,a)].setdefault(i,j)!=j:
                    self.score=-math.inf
                    return
                c=self.next(c,a)
        for k in self.obs:
            self.score+=math.log(sum(p for _,p in self.support(k)))

    def next(self,c,a):
        if not c:
            return (a,) if self.h and a in self.trig else ()
        if a==self.end or len(c)==self.h:
            return ()
        return c+(a,)

    def address(self,c,a):
        if not c:
            return ((),a)
        if self.group=='share':
            return ((-1,),a)
        if self.group=='level':
            return ((-len(c),),a)
        return c,a

    def support(self,k):
        # Use the chosen partition for compilation too.
        if k[0] and k[0][0]>=0:
            k=self.address(*k)
        return super().support(k)

    def forecast(self,w,seen=None):
        c=()
        s=0
        y=[self.lamps[s]]
        information=0.
        for a in w:
            k=self.address(c,a)
            options=self.support(k)
            if seen is not None and (k,s) not in seen:
                seen.add((k,s))
                if (k,s) not in self.uncertain:
                    wts=Counter()
                    for f,p in options:
                        wts[f[s]]+=p
                    self.uncertain[k,s]=1.-sum(x*x for x in wts.values())/sum(wts.values())**2
                information+=self.uncertain[k,s]
            s=options[0][0][s]
            c=self.next(c,a)
            y.append(self.lamps[s])
        return tuple(y),information

    def label(self):
        return self.h,self.end,self.group,self.score


def solve(b,d,bill,variant='full'):
    viable=[]
    for h in range(6):
        for end in ([None] if not h or variant=='clock' else [None,0,1,2,3]):
            for group in (['detail'] if variant=='separate' else
                          ['share'] if h<=1 else ['share','level','detail']):
                m=Segment(b,h,end,group,d,bill)
                bill['structures']+=1
                if math.isfinite(m.score):
                    viable.append(m)
                else:
                    bill['rejected']+=1
    return sorted(viable,key=lambda m:-m.score)


def cold(base,d,variant='full'):
    start=process_time_ns()
    work=Counter()
    b=basis(d[:8],variant!='no_prior')
    pool=solve(b,d,work,variant)
    g=solution(pool,base)
    work['cpu_ns']=process_time_ns()-start
    return g,[m.label() for m in pool],dict(work)


def run(base,prefix,ask,seed,mode='active'):
    from .context_graph import propose
    start=process_time_ns()
    bill=Counter()
    b=basis(prefix,True)
    d=list(prefix)
    events=[]
    for j in range(8):
        rng=Random(f'context/{seed}/{j}')
        pool=solve(b,d,bill)
        if pool and mode=='active':
            w,ev=propose(pool,rng,bill)
        else:
            w=tuple(rng.choices(range(4),k=10))
            ev=dict(forecasts=[p.forecast(w)[0] for p in pool[:4]],fallback=not pool)
        ev.update(prior=digest(d),models=[p.label() for p in pool])
        events.append(ev)
        d.append((w,ask(w)))
    final=solve(b,d,bill)
    g=solution(final,base)
    bill['cpu_ns']=process_time_ns()-start
    return g,d,events,dict(bill),[p.label() for p in final]
