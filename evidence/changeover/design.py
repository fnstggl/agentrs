"""Unlabelled schedules for commissioning. No host imports."""
from random import Random
from itertools import product
from functools import lru_cache
import numpy as np


@lru_cache(1)
def bank():
    return np.array([s for s in product((-1,0,1),repeat=10)
                     if min(s.count(v) for v in (-1,0,1))>=2],np.int8)


def dictionaries(actions,recipes):
    # One entry per potential setting, irrespective of other mechanisms.
    horizon = max(map(len,actions))
    x = np.full((len(actions),horizon),10,np.int8)
    for i,row in enumerate(actions):
        x[i,:len(row)] = row
    d = np.pad(recipes,((0,0),(0,1)),constant_values=-1).T.copy()
    z = np.zeros((len(actions),len(recipes)),np.int8)
    last,stable,immediate,confirm = [z.copy() for _ in range(4)]
    prior = np.full_like(z,-1)
    for job in x.T:
        requested = d[job]
        ready = requested>=0
        immediate += ready & (last!=requested)
        last = np.where(ready,requested,last)
        twice = ready & (prior==requested)
        confirm += twice & (stable!=requested)
        stable = np.where(twice,requested,stable)
        prior = requested
    return immediate,confirm


def balanced():
    r = Random(35371)
    q = []
    x = [[],[0,0]]
    for i in range(30):
        pairs = i%2==0
        w = []
        for _ in range(4 if pairs else 8):
            if not q:
                q = r.sample(range(10),10)
            j = q.pop()
            w += [j]*(2 if pairs else 1)
        x.append(w)
    return x,dict(submitted=32)


def variance():
    r = Random(72123)
    candidates = balanced()[0]
    for i in range(1536):
        length = 8 if i%7 else r.randint(1,8)
        if i%4==0:
            a,b = r.sample(range(10),2)
            w = [a,a,b,b]*2
        elif i%4==1:
            w = r.sample(range(10),8)
        elif i%4==2:
            w = [v for j in r.sample(range(10),4) for v in [j,j]]
        else:
            w = []
            while len(w)<8:
                w += [r.randrange(10)]*r.randint(1,3)
        if w[:length] not in candidates:
            candidates.append(w[:length])
    rng = np.random.default_rng(585681)
    setting = bank()[rng.integers(len(bank()),size=1536)]
    a,b = dictionaries(candidates,setting)
    # Prior covariance across interventions of unlabelled setting sums.
    rates = rng.uniform(1.5,5.5,size=(512,3))
    columns = []
    for d in (a,b):
        u = (d.reshape(len(d),512,3)*rates).sum(2)
        columns.append(u)
    z = np.column_stack(columns)
    z += rng.uniform(8,12,size=z.shape[1])
    z -= z.mean(1,keepdims=True)
    z /= z.shape[1]**.5
    var = np.einsum('ij,ij->i',z,z)
    chosen = []
    proj = np.zeros((len(candidates),32))
    scores = []
    for h in range(32):
        j = h if h<2 else int(var.argmax())
        scores.append(float(var[j]))
        col = z@z[j]-proj[:,:h]@proj[j,:h]
        proj[:,h] = col/(var[j]+.25**2)**.5
        var -= proj[:,h]**2
        chosen.append(candidates[j])
    return chosen,dict(candidates=len(candidates),one_switch=2*len(setting)*len(candidates),
                       gains=scores,submitted=32)
