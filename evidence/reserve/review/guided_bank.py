"""Independent proposal bank readback. No generator, solver or learned evaluator imports."""
import ctypes as ct
from collections import Counter
from functools import lru_cache
import gzip
from io import BytesIO
import json
import math
import os
from pathlib import Path
import string

import numpy as np
from reserve.review import atlas_support as proxy,bench_records as r
check,h=r.check,r.h
KINDS=('single','reserve','fill')
CODES=(string.ascii_uppercase+string.ascii_lowercase)[:45]
UPPER=np.triu_indices(24,1)


@lru_cache(None)
def native():
    lib=ct.CDLL(os.getenv('RESERVE_DECISIONS','work/.cache/reserve_decisions.so'))
    lib.responses.restype=lib.risks.restype=ct.c_int
    lib.responses.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
    lib.risks.argtypes=[ct.c_int]*2+[ct.c_void_p]*3
    return lib


def programs(rows):
    models=[]
    keys=set()
    losses=[]
    for kind,cost,miss,code in rows:
        check(all(type(v) is int and v>=0 for v in (kind,cost,miss)) and kind<3 and
              type(code) is str and len(code)==24,'bank entry')
        ids=[CODES.index(c) for c in code]
        if kind:
            check(len(set(ids))==24,'duplicate job pair')
        m=h.model(KINDS[kind],[h.PAIRS[j] if kind else [j] for j in ids])
        key=kind,proxy.pool_key(m)
        check(key not in keys,'duplicate pool key')
        keys.add(key)
        models.append(m)
        losses.append((cost,miss))
    check(1<=len(models)<=72 and losses==sorted(losses),'rank order and cap')
    return models,np.asarray(losses,np.int32)


def run(bank,x,y=None):
    data=np.asarray([[*h.masks(m),KINDS.index(m[0])] for m in bank],np.int32)
    words=np.ascontiguousarray(x,np.int32)
    check(words.ndim==2 and data.shape==(len(bank),26),'domain')
    target=None
    if y is not None:
        observed=np.asarray(y,np.int32)
        check(observed.shape==words.shape,'trial count')
        target=np.ascontiguousarray(observed^observed[0,0])
    paid=np.empty((len(bank),2),np.int32)
    bits=np.empty((len(bank),words.size),np.uint8)
    check(not native().responses(len(bank),*words.shape,data.ctypes.data,words.ctypes.data,
              None if target is None else target.ctypes.data,bits.ctypes.data,paid.ctypes.data),
          'counter native')
    return bits,paid


def risks(stream,costs):
    stream=np.ascontiguousarray(stream,np.uint8)
    check(stream.ndim==2 and len(stream)==len(costs),'forecast census')
    weights=[math.exp(-1.8*int(v-costs[0])) for v in costs]
    denom=0.
    for p in weights:
        denom+=p
    masses=np.array([q/denom for q in weights],np.float64)
    out=np.empty(len(costs),np.float64)
    check(not native().risks(*stream.shape,stream.ctypes.data,masses.ctypes.data,out.ctypes.data),
          'risk accumulation')
    return out


def main_choice(models,costs,modulo):
    if modulo or len(models)==1:
        return 0
    pred,_=run(models,proxy.proxies())
    values=risks(pred,costs)
    best=0
    for i,v in enumerate(values):
        if costs[i]==costs[0] and v<values[best]-1e-10:
            best=i
    return best


def affinity(model,guide):
    if model[0]=='single':
        return 0.
    pairs=h.masks(model)[1:]
    total=0.
    for i,x in enumerate(pairs):
        for j in range(i):
            if x & pairs[j]:
                total+=float(guide[i,j])
    return (total*2)/24


def alt_choice(models,costs,modulo,guide):
    if modulo:
        return 0
    return max((i for i,d in enumerate(costs) if d==costs[0]),
               key=lambda j:affinity(models[j],guide))


def facts(x,y):
    # Counts in their integer scale before symmetrization.
    m=np.zeros((24,20),np.float32)
    c=np.zeros((24,24,40),np.float32)
    flip=y[0][0]
    for w,v in zip(x,y,strict=True):
        accepted=Counter()
        count=0
        for j,u in zip(w,v,strict=True):
            if not j:
                check(u==flip,'idle polarity')
                continue
            j-=1
            positive=u^flip
            k=min(count//2,4)+5*positive+10*bool(accepted[j])
            m[j,k]+=1
            for i,z in accepted.items():
                if j!=i:
                    c[j,i,k+20*(z>=2)]+=1
            if positive:
                accepted[j]+=1
                count+=1
    a,b=np.log1p(c),np.log1p(m)
    return np.dstack((a+a.swapaxes(0,1),b[:,None]+b[None]))


@lru_cache(None)
def states(root,cache):
    data=json.loads(gzip.decompress((root/'prior.json.gz').read_bytes()))
    results={}
    for record in data:
        g,mode,n=key=tuple(record[k] for k in ('h','mode','epoch'))
        check(key not in results,'singleton checkpoint')
        weights=None
        if cache is not None:
            raw=(cache/str(g)/f'{mode}{n}.npz').read_bytes()
            check(len(raw)==record['size'] and r.digest(raw)==record['file'],'frozen file')
            with np.load(BytesIO(raw),allow_pickle=False) as bundle:
                weights=dict(bundle)
            rows=b''.join(k.encode()+t.tobytes() for k,t in weights.items())
            check(sum(v.size for v in weights.values())==5089 and r.digest(rows)==record['sha'],
                  'parameter digest')
        results[key]=(record['sha'],weights)
    check(len(results)==32,'prior count')
    return results


def logits(A,state,layers):
    # Preserve single precision and the submitted operation order for exact byte locks.
    def linear(z,name):
        return np.matmul(z,state[name+'.weight'].T)+state[name+'.bias']
    def clear(x):
        return x*(1-np.eye(24,dtype=np.float32))[...,None]
    z=clear(np.tanh(linear(A,'emb')))
    for _ in range(layers):
        t=np.moveaxis(z,-1,0)
        pairs=np.moveaxis(t@t,0,-1)/math.sqrt(22)
        means=z.mean(axis=1)
        messages=np.dstack((z,means[:,None]+means[None],pairs))
        z=clear(np.add(z,np.tanh(linear(messages,'update'))))
    p=linear(z,'pred')[:,:,0].astype(float)
    return (p+p.T)/2


def guide(weights,g,mode,x,y,w):
    if mode=='random':
        check(w['prior']=='noise','random control')
        z=np.zeros((24,24),float)
        z[UPPER]=np.random.default_rng(772052).standard_normal(276)
        z=z+z.T
    else:
        task={'scrambled':'scrambled','zero':'local'}.get(mode,'real')
        sha,state=weights[g-388700,task,0 if mode=='initial' else 12]
        check(sha==w['prior'],'prior provenance')
        if state is None:
            return None
        z=logits(facts(x,y),state,0 if mode=='zero' else 2)
    table=np.clip(z-z[UPPER].mean(),-2.5,2.5)
    np.fill_diagonal(table,0.)
    check((r.digest(z.tobytes()),r.digest(table.tobytes()))==(w['logits'],w['guide']),
          'proposal arrays')
    check((float(z[UPPER].min()),float(z[UPPER].max()),float(table[UPPER].std()))==
          (w['minimum'],w['maximum'],w['spread']),'forecast range')
    return table
