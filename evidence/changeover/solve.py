"""Unprivileged searches from a prefix only. Scores select, D01 alone deploys."""
import ctypes as ct
from itertools import combinations
from pathlib import Path
from functools import lru_cache

import numpy as np
from .design import bank,dictionaries
from lab.changeover import build

LIB = Path(__file__).resolve().parents[1]/'work'/'.cache'/'changeover'/'solve.so'
STEPS = ('single','random','coordinate','joint')
SEED = 48282


@lru_cache(1)
def native():
    lib = ct.CDLL(str(LIB))
    i,p = ct.c_int,ct.c_void_p
    lib.profiles.argtypes = [i,i,p,p,i,p,p]
    lib.solve.argtypes = [i,p,p,p,i,p,p,p]
    lib.profiles.restype = lib.solve.restype = i
    return lib


def data(table,y):
    t = np.ascontiguousarray(table,np.int8)
    b = np.ascontiguousarray(y,np.float64)
    if t.ndim!=2 or b.shape!=(t.shape[1],) or not np.isfinite(b).all():
        raise ValueError('table')
    return t,b if b[0]>=0 else -b


def profiles(table,y,ids):
    t,b = data(table,y)
    z = np.ascontiguousarray(ids,np.int32)
    if z.ndim!=2 or z.shape[1]!=3:
        raise ValueError('triples')
    a = np.empty(len(z))
    if native().profiles(len(b),len(t),t.ctypes.data,b.ctypes.data,len(z),
                         z.ctypes.data,a.ctypes.data):
        raise ValueError('score arguments')
    return a


@lru_cache(1)
def partitions():
    # Four jobs in bin 0, put first remaining job in bin 1 to break 1/2 symmetry.
    rows = []
    for large in combinations(range(10),4):
        rest = [j for j in range(10) if j not in large]
        for a,b in combinations(rest[1:],2):
            rows.append([0 if j in large else 1 if j in (rest[0],a,b) else 2
                         for j in range(10)])
    return np.array(rows,np.int8)


def static(x,y):
    z = partitions()
    jobs = np.array([[r.count(j) for j in range(10)] for r in x],np.int8)
    codes = np.vstack([np.arange(10)%3,z])
    cells = (codes[:,None,:]==np.arange(3)[None,:,None]).reshape(-1,10).astype(np.int8)
    t = cells@jobs.T
    loss = profiles(t,y,np.arange(len(t)).reshape(-1,3))
    j = int(loss[1:].argmin())+1
    return {'base':['Original',codes[0].tolist(),float(loss[0])],
            'static':['Rebind',codes[j].tolist(),float(loss[j])]}


def dynamic(kind,table,y):
    t,b = data(table,y)
    recipes = bank()
    if t.shape!=(40950,len(b)) or recipes.shape!=(40950,10) or recipes.dtype!=np.int8 or (
            not recipes.flags.c_contiguous):
        raise ValueError('strings')
    z = np.empty((4,3),np.int32)
    scores = np.empty(4)
    work = np.zeros(11,np.int64)
    if native().solve(len(b),t.ctypes.data,b.ctypes.data,recipes.ctypes.data,SEED,
                      z.ctypes.data,scores.ctypes.data,work.ctypes.data):
        raise ValueError('search')
    choices = {s:[kind,recipes[v].tolist(),float(score)]
               for s,v,score in zip(STEPS,z,scores,strict=True)}
    return choices,dict(work=work.tolist(),ids=z.tolist(),scores=scores.tolist())


def fit(x,y):
    if len(x)!=len(y) or len(x) not in (16,32) or x[:2]!=[[],[0,0]]:
        raise ValueError('prefix')
    choices = static(x,y)
    bill = dict(static=2101,compiled=0,bytes=0,seed=SEED,simulated=2*len(bank())*len(x))
    for kind,table in zip(('Immediate','Confirm'),dictionaries(x,bank()),strict=True):
        local,bill[kind] = dynamic(kind,table.T,y)
        for s,v in local.items():
            if s not in choices or v[2]<choices[s][2]:
                choices[s] = v
    take = 'base' if choices['base'][2] <= (2.5 if len(x)==16 else 4.) else (
        'static' if choices['static'][2]<choices['joint'][2] else 'joint')
    choices['protected'] = choices[take]
    bill['choice'] = take
    return choices,bill


def export(choices,bill):
    out = {}
    for label,(kind,recipe,obj) in choices.items():
        raw = build(kind,recipe).dump()
        out[label] = dict(kind=kind,recipe=recipe,loss=obj,raw=raw)
    bill.update(compiled=len(out),bytes=sum(len(r['raw'].encode()) for r in out.values()))
    return dict(models=out,bill=bill)


def solve(x,y):
    return export(*fit(x,y))
