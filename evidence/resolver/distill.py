"""Fit fractional generative models under identical six-unit deployment outputs."""
from functools import lru_cache
import json
import sys
import numpy as np
from .product import gram,TERMS,START
from .population import gram as conventional,INDEX,posterior,votes
from .predict import priors,propose,condition
from .induce import forecast
from .learn import project
from .quantize import optimize
from .collect import ROOT,archive,read,measure
from .interface import check
from .fit import save
from lab.resolver_weights import weighted
from work.route import digest,canonical,require


@lru_cache(32)
def available(subset):
    pool = [0]+[j for i in subset for j in range(1+120*i,1+120*(i+1))]
    g = gram()
    local = g if len(pool)==len(g) else g[np.ix_(pool,pool)]
    return pool,local


def emit(terms,w):
    p=weighted(terms,w)
    raw=p.dump()
    return dict(terms=terms,w=w,ops=len(p.ops),cells=len(p.initial),raw=raw,**save(raw))


def export(x,y,pr):
    check(x,y)
    y0 = np.array(y)^y[0]
    seen = forecast(x,TERMS[1:])
    post,_,_ = condition(x,seen,y0,pr)
    gate,early,uniform,shuf = map(propose,pr)
    full = list(range((len(TERMS)-1)//120))
    g = gram()
    cross = post@g
    schemes = dict(weighted=(0,gate),six=(0,gate),width=(0,gate),warm=(0,gate),
            untrained=(2,uniform),shuffle=(3,shuf),all_initial=(2,full),same_initial=(2,gate))
    models,plans={},{}
    initial,first = project(g,post[0],gate)
    def add(name,dic,data):
        terms=[dic[i] for i in data['v']]
        models[name]=emit(terms,data['w'])
        plans[name]=data
    for name,(i,subset) in schemes.items():
        pool,k = available(tuple(subset))
        base = [pool.index(t) for t in initial] if name=='warm' else None
        a = optimize(k,cross[i,pool],float(post[i]@cross[i]),6 if name=='six' else 12,
                     warm=base,fixed=name=='width')
        add(name,[TERMS[t] for t in pool],dict(**a,clauses=subset))
    # A separate calculation from public hypotheses. No empirical prior.
    mu,_,log = posterior(votes(x),y0)
    h = conventional()
    j = mu@h[INDEX]
    fullterms = [(9 if i<1024 else 25,i%1024) for i in range(2048)]
    target = float(j[INDEX]@mu)
    small = optimize(h[np.ix_(INDEX,INDEX)],j[INDEX],target)
    add('known',[fullterms[i] for i in INDEX],small)
    add('broad',fullterms,optimize(h,j,target))
    live=models['weighted']
    v,w=live['terms'],live['w']
    active = [i for i,(r,m) in enumerate(v) if (r,m)!=START and r&1]
    def flip(old,b):
        return [(r^(b if i in active else 0),u) for i,(r,u) in enumerate(old)]
    cut = flip(v,1)
    for name,u in [('wcut',cut),('wsham',flip(v,2)),('wrestore',flip(cut,1))]:
        record=models[name]=emit(u,w)
        require((record['ops'],record['cells'])==(live['ops'],live['cells']),'size')
    require(models['wrestore']==live,'identity')
    return dict(models=models,bill=dict(first=first,prior=pr.tolist(),active=active,
            programs=plans,population=log,bytes=sum(q['bytes'] for q in models.values()),
            work={k:sum(q['work'].get(k,0) for q in plans.values())
                  for k in ('offers','pairs','replacements')}))


def run(b,stop=0):
    tapes = read('tapes',b)
    raw=(ROOT/'learning.json').read_bytes()
    data=json.loads(raw)
    def unit(g,k):
        h=(g-593400)%4
        p=priors(data,h)
        d=tapes[g,k]['data']
        caps={}
        for n in (16,32):
            x,y=d['x'][:n],d['y'][:n]
            sha=digest(canonical([x,y]))
            out,c=measure(export,x,y,p)
            require(sha==digest(canonical([x,y])),'history')
            caps[str(n)]=dict(sha=sha,cost=c,**out)
        return dict(g=g,k=k,h=h,source=digest(raw),caps=caps)
    archive('distill',b,unit,stop)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
