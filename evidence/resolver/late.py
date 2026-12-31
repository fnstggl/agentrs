"""Matched revisions from one 16-purchase predictive state, then separate grading."""
from copy import deepcopy
import json
from random import Random
import sys
import numpy as np
from .collect import archive,read,measure,ROOT,host,interface
from .predict import Evidence,priors,propose,condition
from .induce import forecast
from .product import gram,TERMS
from .distill import emit,available
from .quantize import optimize
from .population import votes,posterior,INDEX,gram as baseline
from .judge import budget,evaluate
from work.route import require,canonical,digest


def schedule():
    r=Random(318719)
    solo=[[2*j+1] for j in r.sample(range(10),10)]
    mixed=[[2*j+r.randrange(2) for j in r.sample(range(10),8)] for i in range(13)]
    decisive=[[2*j,2*j+1] for j in r.sample(range(10),8)]
    return [[]]+solo+mixed+decisive


def gather(g,k):
    x=schedule()
    probes=dict(actual=x,neutral=x[:16]+[[]]*16,muted=x[:24]+[[]]*8,
                changed=x[:24]+[list(reversed(u)) for u in x[24:]])
    records={}
    for name,w in probes.items():
        y=list(map(host.sensor(g,k),w))
        interface.check(w,y)
        records[name]=dict(x=w,y=y,bill=interface.costs(w),new=32)
    records['replay']=dict(x=x[:16]*2,y=records['actual']['y'][:16]*2,
                           new=0,bill=interface.costs([]),reused=32)
    for t in records.values():
        require(t['x'][:16]==x[:16] and t['y'][:16]==records['actual']['y'][:16],'prefix')
    return records


def project(p,m):
    pool,k=available(tuple(propose(p[0])))
    q=(m@gram())[0]
    plan=optimize(k,q[pool],float(q@m[0]))
    return dict(model=emit([TERMS[pool[j]] for j in plan['v']],plan['w']),plan=plan)


def fresh(p,x,y,conventional):
    label=np.array(y)^y[0]
    if not conventional:
        z=forecast(x,TERMS[1:])
        m=condition(x,z,label,p)[0]
        return project(p,m)
    mu,_,log=posterior(votes(x),label)
    g=baseline()
    q=mu@g[INDEX]
    plan=optimize(g,q,float(mu@q[INDEX]))
    return dict(model=emit([(9 if i<1024 else 25,i%1024) for i in plan['v']],plan['w']),
                plan=plan,belief=log)


def update(state,x,y):
    m,_,_=state.absorb(x,y)
    obj=project(state.prior,m)
    return dict(**obj,sha=digest(canonical([state.x,state.y])),
                state=digest(m.tobytes()),events=state.tape[-len(x):])


def fit(p,history):
    x,y=history['actual']['x'],history['actual']['y']
    st=Evidence(p)
    early,c=measure(update,st,x[:16],y[:16])
    calls={'first':dict(**early,cost=c)}
    for name,t in history.items():
        def branch():
            a=deepcopy(st)
            half=update(a,t['x'][16:24],t['y'][16:24])
            end=update(a,t['x'][24:],t['y'][24:])
            return half,end
        (half,end),clock=measure(branch)
        calls[name+'24']=dict(**half,cost=clock)
        calls[name]=dict(**end,cost=clock)
    for mode in ('fresh','broad'):
        obj,clock=measure(fresh,p,x,y,mode=='broad')
        calls[mode]=dict(**obj,cost=clock,sha=digest(canonical([x,y])))
    require(calls['actual']['model']==calls['fresh']['model'],'reset')
    require(calls['neutral']['model']==early['model'],'neutral')
    require(all(calls[i+'24']['model']==calls['actual24']['model'] for i in ('muted','changed')),
            'late leakage')
    return calls


def run():
    weights=json.loads((ROOT/'learning.json').read_bytes())
    def unit(g,k):
        h=(g-593400)%4
        purchased,c=measure(gather,g,k)
        calls,d=measure(fit,priors(weights,h),purchased)
        return dict(g=g,k=k,h=h,tapes=purchased,cost=c,solver=d,calls=calls)
    archive('late','tests',unit)


def grade():
    records=read('late','tests')
    def case(g,k):
        rec=records[g,k]
        x=rec['tapes']['actual']['x']
        y=rec['tapes']['actual']['y']
        if k=='Revise':
            require(y[:24]==records[g,'Choose']['tapes']['actual']['y'][:24],'twins')
        w,s=host.goals(g),host.site(g,k)
        target=[2*host.target(s,u) for u in w]
        out={}
        for arm,u in list(rec['calls'].items())+[('frozen',rec['calls']['first'])]:
            n=16 if arm=='first' else 24 if arm.endswith('24') else 32
            name=arm.removesuffix('24')
            t=rec['tapes'].get(name,rec['tapes']['actual'])
            tx,ty=t['x'][:n],t['y'][:n]
            if arm!='frozen':
                require(digest(canonical([tx,ty]))==u['sha'],'fit history')
            q=evaluate(u['model']['raw'],tx,ty,w,target)
            require(u['model']['sha']==q['sha'],'bytes')
            ok=budget(rec['cost']) and budget(rec['solver']) and budget(u['cost'])
            out[arm]=dict(**q,credit=q['quality'] if ok else 0,eligible=ok)
        require(out['first']['pred']==out['frozen']['pred'],'frozen')
        return dict(rows=out,positive=[j+1 for j,b in enumerate(y) if j>=24 and b!=y[0]])
    def unit(g,k):
        out,c=measure(case,g,k)
        return dict(g=g,k=k,cost=c,**out)
    archive('grade-late','tests',unit)


if __name__=='__main__':
    {'run':run,'grade':grade}[sys.argv[1]]()
