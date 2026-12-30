"""Learn finite control over functions of visible state. Pure inference.
No environment, scoring function, acknowledgment map or task name is imported.
Requires a one-to-one observed coordinate in the original device.
"""
from itertools import product
from collections import Counter,defaultdict
from random import Random
import math
from time import process_time_ns
from .run import digest


def basis(prefix,use_old):
    # Recover the old operations from observation pairs only. Omit actions with
    # missing transitions. Include arbitrary functions, even without precedents.
    lamps=sorted({v for w,y in prefix for v in y})
    lamps.remove(prefix[0][1][0])
    lamps.insert(0,prefix[0][1][0])
    old=defaultdict(dict)
    for w,y in prefix:
        for i,a in enumerate(w):
            x,z=lamps.index(y[i]),lamps.index(y[i+1])
            if old[a].setdefault(x,z)!=z:
                raise ValueError('no stable visible coordinate')
    n=len(lamps)
    acts={a:tuple(f[i] for i in range(n)) for a,f in old.items() if len(f)==n}
    root=tuple(range(n))
    missing=tuple(a for a in range(4) if a not in old)
    ops=list(product(root,repeat=n))
    # Half of prior mass on generic functions. The rest backs reuse, including
    # the current-state map. Duplicate operations never increase prior weight.
    common={root}
    if use_old:
        common.update(acts.values())
    prior={op:.5/len(ops)+.5*(op in common)/len(common) for op in ops}
    return lamps,acts,missing,prior


def advance(ctx,a,trig,horizon,retrigger):
    if horizon and a in trig and (not ctx or retrigger):
        return (a,)
    if ctx and len(ctx)<horizon:
        return ctx+(a,)
    return ()


class Hypothesis:
    def __init__(self,b,h,retrigger,rows,bill):
        self.lamps,acts,self.trig,prior=b
        self.h,self.restart=h,retrigger
        self.score=-.8*h-math.log(2 if h else 1)
        self.obs=defaultdict(dict)
        self.cache={}
        self.prior=prior
        self.acts=acts
        for w,y in rows:
            ctx=()
            for a,x,z in zip(w,y,y[1:]):
                bill['evidence_steps']+=1
                i,j=self.lamps.index(x),self.lamps.index(z)
                if self.obs[ctx,a].setdefault(i,j)!=j:
                    self.score=-math.inf
                    return
                ctx=self.next(ctx,a)
        for k in self.obs:
            mass=sum(v for _,v in self.support(k))
            if not mass:
                self.score=-math.inf
                return
            self.score+=math.log(mass)

    def next(self,ctx,a):
        return advance(ctx,a,self.trig,self.h,self.restart)

    def support(self,k):
        if k not in self.cache:
            d=self.obs.get(k,{})
            choices=[(op,p) for op,p in self.prior.items() if all(op[i]==j for i,j in d.items())]
            self.cache[k]=sorted(choices,key=lambda v:-v[1])
        return self.cache[k]

    def forecast(self,w,seen=None):
        ctx=()
        state=0
        y=[self.lamps[state]]
        uncertainty=0.
        for a in w:
            k=(ctx,a)
            options=self.support(k)
            if seen is not None and (k,state) not in seen:
                seen.add((k,state))
                weights=Counter()
                for op,p in options:
                    weights[op[state]]+=p
                if len(weights)>1:
                    uncertainty+=1.-sum(x*x for x in weights.values())/sum(weights.values())**2
            state=options[0][0][state]
            ctx=self.next(ctx,a)
            y.append(self.lamps[state])
        return tuple(y),uncertainty

    def compile(self):
        # Infer reachable state pairs. Minimize the Moore machine before export.
        states=[((),0)]
        ids={states[0]:0}
        g=[]
        y=[]
        for ctx,s in states:
            y.append(self.lamps[s])
            row=[]
            for a in range(4):
                v=(self.next(ctx,a),self.support((ctx,a))[0][0][s])
                if v not in ids:
                    ids[v]=len(states)
                    states.append(v)
                row.append(ids[v])
            g.append(row)
        from .stream_probe import key
        canonical=key(g,y)
        return [list(z[1:]) for z in canonical],[z[0] for z in canonical]


def infer(b,rows,bill):
    pool=[]
    # Search memory timescales from zero up to half the probe length.
    for h in range(6):
        for retrigger in ([False,True] if h else [False]):
            hyp=Hypothesis(b,h,retrigger,rows,bill)
            bill['structures']+=1
            if math.isfinite(hyp.score):
                pool.append(hyp)
            else:
                bill['impossible']+=1
    return sorted(pool,key=lambda h:-h.score)


def propose(pool,rng,bill):
    # Some words are sampled uniformly. Others deliberately visit the part of
    # the alphabet not commissioned. Compare plausible horizons and transitions.
    options=[]
    trig=pool[0].trig
    for i in range(128):
        extra=(i%4)*trig
        options.append(tuple(rng.choices(tuple(range(4))+extra,k=10)))
    models=pool[:4]
    weights=[math.exp(m.score-models[0].score) for m in models]
    def utility(w):
        preds=Counter()
        score=0.
        for p,m in zip(weights,models):
            y,u=m.forecast(w,set())
            bill['lookahead']+=len(w)
            preds[y]+=p
            score+=p*u
        total=sum(weights)
        return score/total+1.-sum(x*x for x in preds.values())/total**2
    w=max(options,key=utility)
    return w,dict(forecasts=[m.forecast(w)[0] for m in models],
                offers=digest(options),scores=[m.score for m in models])


def solution(pool,base):
    if not pool:
        return base['graph']
    return pool[0].compile()[0]


def cold(base,d,use=True):
    bill=Counter()
    b=basis(d[:8],use)
    pool=infer(b,d,bill)
    g=solution(pool,base)
    return g,dict(bill),[(p.h,p.restart,p.score) for p in pool]


def run(base,prefix,ask,seed,mode='live'):
    start=process_time_ns()
    bill=Counter()
    b=basis(prefix,mode!='no_reuse')
    d=list(prefix)
    events=[]
    for j in range(8):
        rng=Random(f'context/{seed}/{j}')
        pool=infer(b,d,bill)
        if pool and mode!='random':
            w,ev=propose(pool,rng,bill)
        else:
            w=tuple(rng.choices(range(4),k=10))
            ev=dict(forecasts=[p.forecast(w)[0] for p in pool[:4]],fallback=not pool)
        ev.update(prior=digest(d),models=[(p.h,p.restart) for p in pool])
        events.append(ev)
        d.append((w,ask(w)))
    final=infer(b,d,bill)
    g=solution(final,base)
    bill['cpu_ns']=process_time_ns()-start
    return g,d,events,dict(bill),[(p.h,p.restart,p.score) for p in final]
