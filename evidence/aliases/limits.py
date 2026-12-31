"""Conditional early-data limits. Evaluation only. Simulations use no test words."""
import ctypes as ct
from random import Random
from math import sqrt,log
from itertools import combinations
import json
import sys
import numpy as np
from . import pooled
from .acquire import ROOT,CACHE,measure,read
from .host import source, KINDS
from lab.aliases import build,execute
from work.route import canonical,digest,require,commit_once

N,M = 16384,256
EPS = sqrt(log(48/.05)/(8*N))+1e-6


def draw(seed):
    r = Random(seed)
    def clone():
        return r.sample(range(4),2)+[r.randrange(4096)]
    def step():
        return clone() if r.getrandbits(1) else [r.randrange(4),r.getrandbits(1)]
    out = []
    for _ in range(N):
        hist = [step() for _ in range(r.randint(6,10))]
        h = r.randrange(128)
        if h<42:
            hist.extend([step(),step(),[r.randrange(4)]])
        else:
            link = clone()
            hist.extend([link,[link[h%2],r.getrandbits(1)],[link[1-h%2]]])
        out.append(hist)
    return out


def project(rule):
    block = {i:j for j,t in enumerate(rule) for i in t}
    s = [(-1 if i in [p[2] for p in rule] else 1) for i in range(12)]
    coeff = [2*1695-4096]+[686*v for v in s]
    coeff += [s[i]*s[j]*(686 if block[i]==block[j] else -98) for i,j in combinations(range(12),2)]
    return [round(v*320/4096) for v in coeff]


def compute(t,e,s,seed,baseline):
    g,k = t['g'],t['k']
    law = pooled.MODES.index(k)
    _,rule,sign = source(g,k)
    p = pooled.Posterior()
    for w,y in zip(t['data']['x'][:16],t['data']['y'][:16],strict=True):
        p.update(pooled.form(w),y)
    err = p.errors[law-2]
    h = np.bincount(err,minlength=17)
    prob = np.array([15**(i if sign else 16-i)*int(count) for i,count in enumerate(h)],float)
    rng = np.random.default_rng(870001+seed)
    z = rng.choice(17,size=(N,M),p=prob/prob.sum())
    start = np.cumsum(h)-h
    ids = np.ascontiguousarray(p.bank[law-2,start[z]+rng.integers(h[z])],dtype='u4')
    words = draw(550000+seed)
    packed = pooled.packed(words)
    ones = np.zeros(N,dtype='u4')
    impl = ct.CDLL(str(CACHE/'libminority.so')).minority
    impl.argtypes = [ct.c_int]*3+[ct.c_void_p]*4
    require(not impl(law,N,M,p.rules.ctypes.data,ids.ctypes.data,packed.ctypes.data,
                     ones.ctypes.data),'conditional display')
    for i in (0,19,16383):
        atoms = np.column_stack([np.full(M,law),np.zeros(M,int),p.rules[ids[i]]])
        require(ones[i]==pooled.displayed(atoms,packed[i:i+1]).sum(),'bias')
    minority = int(np.minimum(ones,M-ones).sum())
    loss = {}
    for a in ('live','aggregate','expansion','linear'):
        raw = e['caps']['16']['raw'][a]
        head = s['arms'][a]['16']['head']
        bits = execute(raw,words)^head^sign
        loss[a] = int(np.where(bits,M-ones,ones).sum())
    oracle = execute(build(k,rule).dump(),words)
    projected = execute(build(k,weights=project(rule)).dump(),words)
    diff = int(sum(oracle!=projected))
    cap = 1-min(.5-2*baseline,max(0,minority/(N*M)-EPS))
    return dict(buyer=t['buyer'],g=g,k=k,seed=seed,h=h.tolist(),words=digest(packed.tobytes()),
                draws=digest(ids.tobytes()),ones=digest(ones.tobytes()),minority=minority,
                upper=cap,loss=loss,oracle_compression=diff)


def main(buyer):
    ref = json.loads((ROOT/'review'/'alias_limits.json').read_bytes())
    bank = {h:read(h,buyer) for h in ('tapes','emitted','written')}
    out = []
    for i,triplet in enumerate(zip(*bank.values(),strict=True)):
        t,e,s = triplet
        k = t['k']
        if k not in KINDS[3:]:
            continue
        base = 1-ref['expected'][k]['0']['accuracy']
        idx = i+100*('fixed','committee','pooled').index(buyer)
        p = CACHE/f'limits-{idx}.json'
        if not p.exists():
            r,cost = measure(compute,t,e,s,idx,base)
            commit_once(p,canonical(dict(r,cost=cost)))
        out.append(json.loads(p.read_bytes()))
        if len(out)%4==0:
            print(buyer,len(out),flush=True)
    require(len(out)==16,'scope')
    commit_once(ROOT/f'limits-{buyer}.json',canonical(dict(n=N,m=M,epsilon=EPS,rows=out))+b'\n')


if __name__=='__main__':
    main(sys.argv[1])
