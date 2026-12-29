"""D07 mechanism controls. No paid investigation claim. Restrict edits to one edge."""
from copy import deepcopy
from itertools import product
from random import Random
from dataclasses import asdict
import json
from word_exact import _compare
from lift_audit import equal
from word_agent import deploy_from_arrays
from .propose import edit
from .graph import check
from .cost import Meter
from .refit import geometry,refit,forecast
from .posterior import revise
from .export import compile_table,materialize


def prefix():
    return [(0,)*i for i in range(1,9)]


def truth(model,words):
    f=deploy_from_arrays(model['graph'],model['labels'])
    return [(w,f(w)) for w in words]


def twins(seed):
    """All 12 possible recipients emit zeros on the same eight commissioning words."""
    r=Random(seed)
    a,b,c=r.sample([1,2,3],3)
    labels=r.sample([1,2,3],3)
    root=[int(j==a) for j in range(4)]
    old=dict(graph=[root[:],root[:]],labels=[0,labels[0]])
    out={}
    for name in ('keep','relabel','input','state','interaction','absent'):
        pair=[]
        for i,j in enumerate((b,c)):
            z=deepcopy(old)
            if name=='relabel':
                z['labels'][1]=labels[i+1]
            elif name=='input':
                z['graph'][0][j]=1
            elif name=='interaction':
                z['graph'][1][j]=1
            elif name in ('state','absent'):
                z['graph'][0][j]=2
                z['graph'].append(root[:])
                z['labels'].append(labels[1])
                if name=='absent':
                    z['graph'][2][a]=3
                    z['graph'].append(root[:])
                    z['labels'].append(labels[2])
            pair.append(z)
        out[name]=(old,*pair)
    return out


def assay(base,proposal,rank,m):
    """Candidates see only observed traces. Keep logged attempts including no-ops."""
    entries=[dict(candidate=base,tokens=[]),*edit(base,proposal,m,limit=64)]
    unique={}
    for e in entries:
        if e['candidate'] is not None:
            key=geometry(e['candidate'])
            if key not in unique:
                unique[key]=(refit(key,proposal,m),e['tokens'])
    start,*options=[z[0] for z in unique.values()]
    post=revise(start,options[:4],options[4:],rank,m,reserve=64)
    chosen=next(r['model'] for r in post if r['model'] is not None)
    return geometry(chosen),unique,entries


def reverse(base,c,tokens):
    out=deepcopy(c)
    if tokens:
        _,s,u,*_=tokens
        out['graph'][s][u]=base['graph'][s][u]
    return out


def evaluate(base,target,key,tokens,fit,questions,m):
    model=refit(key,fit,m)
    clean=materialize(compile_table(model['graph'],model['labels']),len(model['labels']))
    check(clean==model)
    broken=reverse(base,model,tokens)
    restored=deepcopy(broken)
    if tokens:
        _,s,u,*_=tokens
        restored['graph'][s][u]=clean['graph'][s][u]
    check(restored==clean)
    gold=truth(target,questions)
    def quality(c):
        return sum(p[-1]==y[-1] for p,(_,y) in zip(forecast(c,questions,m),gold))/len(questions)
    exact=_compare(target,clean)['exact']
    check(exact==equal(target,clean))
    return dict(quality=quality(clean),cut=quality(broken),restored=quality(restored),
                exact=exact,changed=bool(tokens),tokens=tokens)


def screen(seed,m):
    rows=[]
    questions=list(product(range(4),repeat=4))
    words=list(product(range(4),repeat=2))
    for name,(base,*pair) in twins(seed).items():
        for side,target in enumerate(pair):
            # Fixed diagnostic probes, fresh validation, independent label permutation.
            proposal=truth(target,prefix()+words)
            rank=truth(target,list(product(range(4),repeat=3)))
            key,unique,log=assay(base,proposal,rank,m)
            fresh=dict(graph=target['graph'],labels=[(j+1)%4 for j in target['labels']])
            fit=truth(fresh,words)
            m.add('deployment',steps=len(proposal)+len(rank)+len(fit))
            result=evaluate(base,fresh,key,unique[key][1],fit,questions,m)
            # Retrospective coverage on refit candidates only after the choice.
            hits=[g for g in unique if _compare(fresh,refit(g,fit,m))['exact']]
            rows.append(dict(seed=seed,name=name,side=side,covered=bool(hits),
                             candidates=len(unique),attempts=len(log)-1,**result))
    return rows


if __name__=='__main__':
    m=Meter()
    rows=[r for i in range(611,619) for r in screen(i,m)]
    m.tick('verification')
    print(json.dumps(dict(rows=rows,bill=asdict(m.bill())),separators=(',',':')))
