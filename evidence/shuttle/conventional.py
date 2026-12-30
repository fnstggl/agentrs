"""Conventional proposals, commitment and trial selection from public rows."""
from collections import Counter
from itertools import product
from random import Random
import numpy as np
from lab.shuttle import compile_rule,fit,check
from work.route import canonical,digest
from .dynamics import simulate
from .shuttle_sat import solve


DEFAULT=tuple(tuple((j+d)%8 for j in range(8)) for d in (1,3,5))
TRIALS=np.repeat(np.arange(256,dtype=np.uint16),81)
WORDS=np.tile(np.array(list(product(range(3),repeat=4)),dtype=np.uint8),(256,1))


def stream(seed,n,length):
    rng=Random(seed)
    return tuple((rng.randrange(256),tuple(rng.randrange(3) for _ in range(length))) for _ in range(n))


def arrays(examples):
    starts,words=zip(*examples,strict=True)
    return np.asarray(starts,dtype=np.uint16),np.asarray(words,dtype=np.uint8)


PROXY=arrays(stream(494320,1024,12))


def default(rows):
    check(rows[0][0]==0)
    return ('plain',DEFAULT,-1,-1,rows[0][2][0])


def agrees(model,rows):
    a=arrays([(u,w) for u,w,y in rows])
    return simulate(model,*a).tolist()==[sum(v<<i for i,v in enumerate(y)) for u,w,y in rows]


def bank(rows,n=128,engine='sat'):
    if engine=='sat':
        models,cost=solve(rows,count=n,budget=50000)
    else:
        from .factor import solve as alternate
        check(engine=='factor')
        models,cost=alternate(rows,count=n)
    base=default(rows)
    hit=agrees(base,rows)
    if hit and base not in models:
        check(not cost['complete'])
        models=[*models,base]
    check(len(models)==len(set(models)) and all(agrees(s,rows) for s in models))
    stats=dict(cost=cost,n=len(models),base=hit,kinds=Counter(v[0] for v in models),
               bank=digest(canonical(models)))
    return models,stats


def disagreement(rows,otherwise):
    models,stats=bank(rows,32)
    if not models:
        stats.update(fallback=True)
        return otherwise,stats
    forecasts=np.array([simulate(s,TRIALS,WORDS) for s in models])
    hist=np.zeros((16,len(TRIALS)),np.int32)
    where=np.arange(len(TRIALS))
    for ys in forecasts:
        hist[ys,where]+=1
    gain=len(models)**2-(hist*hist).sum(axis=0)
    j=int(gain.argmax())
    if not gain[j]:
        u,xs=otherwise
        j=81*u+sum(x*3**(3-t) for t,x in enumerate(xs))
    stats.update(disagreement=int(gain[j]),votes=hist[:,j].tolist(),
                 forecast=digest(forecasts.astype('<u2').tobytes()),
                 events=len(models)*4*len(TRIALS))
    return (int(TRIALS[j]),tuple(map(int,WORDS[j]))),stats


def choices(rows,models,record):
    base=default(rows)
    result=dict(installation=base)
    if models:
        values=np.asarray([simulate(s,*PROXY)>>11 for s in models],dtype=np.int64)
        weights=np.array([{'plain':24,'memory':4,'load':1}[s[0]] for s in models])
        def medoid(w):
            votes=w@values
            loss=np.where(values,w.sum()-votes,votes).sum(axis=1)
            return models[int(loss.argmin())]
        result.update(first=models[0],uniform=medoid(np.ones_like(weights)),
                      weighted=medoid(weights))
        plain=next((s for s in models if s[0]=='plain'),None)
        record.update(plain_found=plain is not None,
                      proxy_events=values.size*12,
                      proxy=digest(values.astype(np.uint8).tobytes()))
        result['plain']=plain if plain is not None else base
        if record['base']:
            result={k:base for k in result}
    else:
        result.update(first=base,uniform=base,weighted=base,plain=base)
        record.update(fallback=True,plain_found=False,proxy_events=0)
    return result


def freeze(rows,engine='sat'):
    models,stats=bank(rows,engine=engine)
    selected=choices(rows,models,stats)
    pool={}
    arms={}
    for key,rule in selected.items():
        vm=compile_rule(rule)
        raw=vm.dump()
        name=digest(raw.encode())
        if name not in pool:
            pool[name]=dict(rule=rule,raw=raw,head=fit(raw,rows))
        check(pool[name]['rule']==rule)
        arms[key]=name
    return dict(stats=stats,models=models,pool=pool,arms=arms)
