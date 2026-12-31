"""Apply a single empirical grammar prior to paid histories and export cold D01."""
import json
from math import comb
from random import Random
import sys
import numpy as np
from work.route import require,canonical,digest
from .collect import ROOT,archive,read,measure
from .interface import check
from .product import TERMS,gram
from .syntax import compile_terms,rules
from .predict import Evidence,priors,propose,NAMES
from .fit import save


def project(g,m,subset,restart=False):
    pool = np.array([0]+[j for i in subset for j in range(1+120*i,121+120*i)])
    q = g@m
    a = g.diagonal()[pool]
    def score(v):
        return float(m@q+g[np.ix_(v,v)].mean()-2*q[v].mean())
    def select(src):
        path = []
        v = src.copy()
        comparisons = 0
        for _ in range(10):
            changes = 0
            for j,old in enumerate(v):
                others = v[:j]+v[j+1:]
                cost = a+2*g[np.ix_(others,pool)].sum(0)-12*q[pool]
                x = int(pool[cost.argmin()])
                comparisons+=len(pool)
                base = g[old,old]+2*g[others,old].sum()-12*q[old]
                if cost.min()<base-1.e-12:
                    v[j] = x
                    path.append([j,x])
                    changes+=1
            if not changes:
                break
        return dict(start=src,edits=path,v=v,loss=score(v),comparisons=comparisons)
    v = []
    approx = np.zeros(len(pool))
    for i in range(1,7):
        j = int(pool[(a+2*approx-2*i*q[pool]).argmin()])
        v.append(j)
        approx+=g[j,pool]
    rounds = [select(v)]
    if restart:
        rounds.append(select(pool[np.argsort(-m[pool],kind='stable')[:6]].tolist()))
    chosen = min(rounds,key=lambda r:r['loss'])
    require(chosen['loss']>=-1.e-10,'population objective')
    return chosen['v'],dict(rules=list(subset),rounds=rounds,loss=chosen['loss'],
            evaluated=6*len(pool)+sum(r['comparisons'] for r in rounds))


def crossing(prior):
    live,early,uniform,shuffled = map(propose,prior)
    full = list(range(len(rules())))
    random = Random(809793).sample(full,2)
    return dict(live=(0,live),early=(1,early),initial=(2,uniform),shuffle=(3,shuffled),
            all_live=(0,full),all_initial=(2,full),same_initial=(2,live),
            same_shuffle=(3,live),random=(0,random),fresh=(0,live))


def model(terms):
    p = compile_terms(terms)
    raw = p.dump()
    return dict(terms=terms,ops=len(p.ops),cells=len(p.initial),raw=raw,**save(raw))


def ablate(indices):
    live = [TERMS[i] for i in indices]
    active = [j for j,i in enumerate(indices) if i!=0 and TERMS[i][0]&1]
    def flip(v,b):
        return [(r^(b if j in active else 0),u) for j,(r,u) in enumerate(v)]
    cut,sham = flip(live,1),flip(live,2)
    return active,dict(cut=model(cut),sham=model(sham),restore=model(flip(cut,1)))


def export(x,y,p):
    check(x,y)
    state = Evidence(p)
    m,laws,prob = state.absorb(x,y)
    plans,models = {},{}
    g = gram()
    for arm,(i,subset) in crossing(p).items():
        v,plan = project(g,m[i],subset,arm=='fresh')
        plans[arm] = dict(**plan,index=i,steps=v)
        models[arm] = model([TERMS[j] for j in v])
    active,cuts = ablate(plans['live']['steps'])
    models.update(cuts)
    require(models['restore']==models['live'],'restoration')
    require(all((a['ops'],a['cells'])==(models['live']['ops'],models['live']['cells'])
                for a in cuts.values()),'size')
    bill = dict(events=state.tape,priors=p.tolist(),names=NAMES,
                choices=plans,active=active,terms=len(TERMS),predicted=len(x)*(len(TERMS)-1),
                triples=len(x)*len(rules())*comb(122,3),
                scores=sum(z['evaluated'] for z in plans.values()),
                bytes=sum(z['bytes'] for z in models.values()))
    return dict(models=models,bill=bill)


def run(b,stop=0):
    tapes = read('tapes',b)
    raw = (ROOT/'learning.json').read_bytes()
    data = json.loads(raw)
    def unit(g,k):
        h = (g-593400)%4
        p = priors(data,h)
        d = tapes[g,k]['data']
        caps = {}
        for n in (16,32):
            x,y = d['x'][:n],d['y'][:n]
            sha = digest(canonical([x,y]))
            out,c = measure(export,x,y,p)
            require(digest(canonical([x,y]))==sha,'modified history')
            caps[str(n)] = dict(sha=sha,cost=c,**out)
        require(caps['16']['bill']['events']==caps['32']['bill']['events'][:16],'prefix')
        return dict(g=g,k=k,h=h,source=digest(raw),caps=caps)
    archive('learned',b,unit,stop)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
